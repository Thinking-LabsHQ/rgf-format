// RGF embedded executive v2: full memory circuit - key rows in gate+up,
// value direction in down columns, across the 5 memory layers.
// keys decide WHEN the memory fires (question-frame direction),
// values decide WHAT it recalls (value-content direction).

#![no_std]

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[link(wasm_import_module = "rgf_host")]
extern "C" {
    fn rgf_host_read_weights(tensor_id: u32, offset: u32, len: u32, out_ptr: *mut f32) -> i32;
    fn rgf_host_write_weights(tensor_id: u32, offset: u32, len: u32, in_ptr: *const f32) -> i32;
    fn rgf_host_probe_text(text_ptr: *const u8, text_len: u32, layer: u32, out_ptr: *mut f32) -> i32;
    fn rgf_host_log(level: u32, msg_ptr: *const u8, msg_len: u32);
    fn rgf_host_slot_alloc(count: u32) -> i32;
    fn rgf_host_token_embed(text_ptr: *const u8, text_len: u32, out_ptr: *mut f32) -> i32;
}

fn log(msg: &str) {
    unsafe { rgf_host_log(1, msg.as_ptr(), msg.len() as u32) }
}

fn sqrt_newton(x: f32) -> f32 {
    if x <= 0.0 { return 0.0 }
    let mut g = if x >= 1.0 { x } else { 1.0 };
    for _ in 0..24 { g = 0.5 * (g + x / g) }
    g
}

const DIM: usize = 2048;
static mut POSBUF: [f32; DIM] = [0.0; DIM];
static mut NEGBUF: [f32; DIM] = [0.0; DIM];
static mut KEYDIR: [f32; DIM] = [0.0; DIM];
static mut VALDIR: [f32; DIM] = [0.0; DIM];
static mut ROW: [f32; DIM] = [0.0; DIM];

fn probe(text: &str, layer: u32, out: *mut f32) -> i32 {
    unsafe { rgf_host_probe_text(text.as_ptr(), text.len() as u32, layer, out) }
}

// contrast direction = positive minus negative, normalized. returns norm.
static mut NEGACC: [f32; DIM] = [0.0; DIM];

fn contrast(pos: &str, neg: &str, layer: u32, dir: *mut f32) -> f32 {
    // negatives arrive separated by newline: probe each, subtract the mean.
    // sibling questions among the negatives carve selectivity against the
    // memories already present - pattern separation at write time.
    unsafe {
        if probe(pos, layer, POSBUF.as_mut_ptr()) != 0 { return -1.0 }
        for i in 0..DIM { NEGACC[i] = 0.0 }
        let mut count = 0f32;
        let bytes = neg.as_bytes();
        let mut start = 0usize;
        let total = bytes.len();
        loop {
            let mut end = start;
            while end < total && bytes[end] != b'\n' { end += 1 }
            if end > start {
                let piece = core::str::from_utf8_unchecked(&bytes[start..end]);
                if probe(piece, layer, NEGBUF.as_mut_ptr()) != 0 { return -1.0 }
                for i in 0..DIM { NEGACC[i] += NEGBUF[i] }
                count += 1.0;
            }
            if end >= total { break }
            start = end + 1;
        }
        if count < 1.0 { return -1.0 }
        let mut n = 0f32;
        for i in 0..DIM {
            let d = POSBUF[i] - NEGACC[i] / count;
            *dir.add(i) = d;
            n += d * d;
        }
        n = sqrt_newton(n);
        if n > 1e-9 {
            for i in 0..DIM { *dir.add(i) /= n }
        }
        n
    }
}

// tensor id encoding: kind*100+layer (kind 0=gate rows, 1=up rows, 2=down cols)
#[no_mangle]
pub extern "C" fn rgf_memory_write(
    qpos_ptr: *const u8, qpos_len: u32,   // question frame (positive key probe)
    qneg_ptr: *const u8, qneg_len: u32,   // neutral frame (negative key probe)
    vpos_ptr: *const u8, vpos_len: u32,   // value content text
    vneg_ptr: *const u8, vneg_len: u32,   // neutral for value contrast
) -> i32 {
    let qpos = unsafe { core::str::from_utf8_unchecked(core::slice::from_raw_parts(qpos_ptr, qpos_len as usize)) };
    let qneg = unsafe { core::str::from_utf8_unchecked(core::slice::from_raw_parts(qneg_ptr, qneg_len as usize)) };
    let vpos = unsafe { core::str::from_utf8_unchecked(core::slice::from_raw_parts(vpos_ptr, vpos_len as usize)) };
    let vneg = unsafe { core::str::from_utf8_unchecked(core::slice::from_raw_parts(vneg_ptr, vneg_len as usize)) };
    log("v2: capturing key direction");
    let kn = contrast(qpos, qneg, 25, unsafe { KEYDIR.as_mut_ptr() });
    if kn <= 1e-6 { log("key capture failed"); return -1 }
    log("v2: value direction from token embedding table");
    // the value must decode to the target tokens through the lm head: use the
    // token embedding row itself (tied embeddings) instead of a contextual
    // probe, which lives in the wrong space for generation.
    let trc = unsafe { rgf_host_token_embed(vpos.as_ptr(), vpos.len() as u32, VALDIR.as_mut_ptr()) };
    if trc != 0 { log("token embed failed"); return -2 }
    unsafe {
        let mut n = 0f32;
        for i in 0..DIM { n += VALDIR[i] * VALDIR[i] }
        n = sqrt_newton(n);
        if n < 1e-9 { log("token embed zero"); return -2 }
        for i in 0..DIM { VALDIR[i] /= n }
    }
    let _ = vneg;
    let slot = unsafe { rgf_host_slot_alloc(1) };
    if slot < 0 { log("no slots"); return -3 }
    let slot = slot as u32;
    // write parameters distilled from the validated runtime config:
    // gate/up rows get the key direction at moderate gain, replicated over the
    // fact's 8 rows with alternating sign structure so the activation survives
    // the ffn nonlinearity; down columns get the value direction.
    let gate_gain = 0.8f32;
    let up_gain = 0.8f32;
    let val_gain = 0.7f32;
    for layer in 23u32..28 {
        let gate_id = 0 * 100 + layer;
        let up_id = 1 * 100 + layer;
        let down_id = 2 * 100 + layer;
        // 8 rows per fact slot: rows slot*8..slot*8+7 inside memory rows
        for r in 0..8u32 {
            let rowoff = (slot * 8 + r) * DIM as u32;
            let s = if r % 2 == 0 { 1.0f32 } else { 0.85 };
            unsafe {
                for i in 0..DIM { ROW[i] = KEYDIR[i] * gate_gain * s }
                if rgf_host_write_weights(gate_id, rowoff, DIM as u32, ROW.as_ptr()) != 0 {
                    log("gate write rejected"); return -4
                }
                for i in 0..DIM { ROW[i] = KEYDIR[i] * up_gain * s }
                if rgf_host_write_weights(up_id, rowoff, DIM as u32, ROW.as_ptr()) != 0 {
                    log("up write rejected"); return -5
                }
            }
        }
        // value: one write per layer covering all down rows
        unsafe {
            for i in 0..DIM { ROW[i] = VALDIR[i] * val_gain }
            if rgf_host_write_weights(down_id, slot * 8, DIM as u32, ROW.as_ptr()) != 0 {
                log("down write rejected"); return -6
            }
        }
    }
    log("v2: memory circuit written across layers 23-27");
    0
}
