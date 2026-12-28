// rgf probe server: exposes per-layer input activations AND graph tensor
// captures (ffn_norm-N, the geometry memory keys actually read) over http.
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include <set>
#include "llama.h"
#include "ggml.h"
#include "httplib.h"

struct tensor_capture_data {
    std::vector<uint8_t> bytes;
    int64_t ne[4] = {};
    int64_t nb[4] = {};
    ggml_type type = GGML_TYPE_F32;
};
struct capture_state {
    std::set<std::string> wanted;
    std::map<std::string, tensor_capture_data> tensors;
};
static capture_state g_capture;
static std::string g_tensor_base;
static std::set<std::string> g_allnames;

static bool tensor_capture_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * captures = static_cast<capture_state *>(user_data);
    if (!captures || !tensor || !tensor->name) return false;
    if (ask) g_allnames.insert(tensor->name);
    if (!captures->wanted.count(tensor->name)) return false;
    if (ask) return true;
    tensor_capture_data data;
    data.type = tensor->type;
    for (int i = 0; i < 4; ++i) { data.ne[i] = tensor->ne[i]; data.nb[i] = tensor->nb[i]; }
    const size_t nbytes = ggml_nbytes(tensor);
    data.bytes.resize(nbytes);
    if (tensor->data && nbytes > 0) std::memcpy(data.bytes.data(), tensor->data, nbytes);
    captures->tensors[tensor->name] = std::move(data);
    return true;
}

static std::vector<float> extract_token(const tensor_capture_data & data, int64_t token) {
    if (data.type != GGML_TYPE_F32 || data.ne[0] <= 0 || data.bytes.empty()) return {};
    const int64_t dim = data.ne[0];
    int64_t ntok = data.ne[1] > 0 ? data.ne[1] : 1;
    if (token < 0) token = ntok - 1;
    if (token >= ntok) return {};
    std::vector<float> out(size_t(dim), 0.0f);
    for (int64_t i = 0; i < dim; ++i) {
        const int64_t offset = i * data.nb[0] + token * data.nb[1];
        if (offset < 0 || uint64_t(offset + sizeof(float)) > data.bytes.size()) return {};
        std::memcpy(&out[size_t(i)], data.bytes.data() + offset, sizeof(float));
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: probe-server model.gguf port\n");
        return 1;
    }
    const char * model_path = argv[1];
    const int port = atoi(argv[2]);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 2048;
    cparams.embeddings = true;
    cparams.n_threads = 8;
    cparams.cb_eval = tensor_capture_callback;
    cparams.cb_eval_user_data = &g_capture;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);

    httplib::Server srv;
    auto decode_text = [&](const std::string & text, int layer) -> int {
        int n_max = 2048;
        std::vector<llama_token> toks(n_max);
        int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), n_max, true, true);
        if (n < 0) return -1;
        toks.resize(n);
        g_capture.wanted.clear();
        g_capture.tensors.clear();
        if (layer >= 0) {
            {
            std::string base = "ffn_norm";
            if (!g_tensor_base.empty()) base = g_tensor_base;
            g_capture.wanted.insert(base + "-" + std::to_string(layer));
        }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_get_one(toks.data(), n);
        if (llama_decode(ctx, batch) != 0) return -2;
        return n;
    };

    srv.Get("/capture", [&](const httplib::Request & req, httplib::Response & res) {
        if (!req.has_param("text") || !req.has_param("layer")) {
            res.status = 400;
            res.set_content("{\"error\":\"need text and layer\"}", "application/json");
            return;
        }
        std::string text = req.get_param_value("text");
        int layer = atoi(req.get_param_value("layer").c_str());
        g_tensor_base = req.has_param("tensor") ? req.get_param_value("tensor") : "ffn_norm";
        int n = decode_text(text, layer);
        if (n < 0) { res.status = 500; res.set_content("{\"error\":\"decode failed\"}", "application/json"); return; }
        const std::string name = g_tensor_base.empty()?"ffn_norm-"+std::to_string(layer):g_tensor_base+"-"+std::to_string(layer);
        auto it = g_capture.tensors.find(name);
        if (it == g_capture.tensors.end()) {
            res.status = 500;
            res.set_content("{\"error\":\"tensor not captured\"}", "application/json");
            return;
        }
        bool last_only = !req.has_param("pos") || req.get_param_value("pos") == "last";
        std::vector<float> vec;
        if (last_only) {
            vec = extract_token(it->second, -1);
        } else {
            // mean pool across tokens
            int64_t ntok = it->second.ne[1] > 0 ? it->second.ne[1] : 1;
            std::vector<float> acc;
            for (int64_t t = 0; t < ntok; ++t) {
                auto v = extract_token(it->second, t);
                if (v.empty()) continue;
                if (acc.empty()) acc.resize(v.size(), 0.0f);
                for (size_t i = 0; i < v.size(); ++i) acc[i] += v[i] / ntok;
            }
            vec = acc;
        }
        if (vec.empty()) { res.status = 500; res.set_content("{\"error\":\"extract failed\"}", "application/json"); return; }
        std::string out = "{\"embedding\":[";
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i) out += ",";
            char buf[32];
            snprintf(buf, sizeof buf, "%.6f", vec[i]);
            out += buf;
        }
        out += "]}";
        res.set_content(out, "application/json");
    });

    srv.Get("/probe", [&](const httplib::Request & req, httplib::Response & res) {
        if (!req.has_param("text") || !req.has_param("layer")) {
            res.status = 400;
            res.set_content("{\"error\":\"need text and layer\"}", "application/json");
            return;
        }
        std::string text = req.get_param_value("text");
        int layer = atoi(req.get_param_value("layer").c_str());
        int n = decode_text(text, -1);
        if (n < 0) { res.status = 500; res.set_content("{\"error\":\"decode failed\"}", "application/json"); return; }
        float * emb = llama_get_embeddings_layer_inp(ctx, (uint32_t) layer);
        if (!emb) {
            res.status = 500;
            res.set_content("{\"error\":\"no capture for layer\"}", "application/json");
            return;
        }
        bool last_only = req.has_param("pos") && req.get_param_value("pos") == "last";
        std::vector<double> pooled(n_embd, 0.0);
        if (last_only) {
            const float * row = emb + (size_t) (n - 1) * n_embd;
            for (int i = 0; i < n_embd; ++i) pooled[i] = row[i];
        } else {
            for (int t = 0; t < n; ++t) {
                const float * row = emb + (size_t) t * n_embd;
                for (int i = 0; i < n_embd; ++i) pooled[i] += row[i] / n;
            }
        }
        std::string out = "{\"embedding\":[";
        for (int i = 0; i < n_embd; ++i) {
            if (i) out += ",";
            char buf[32];
            snprintf(buf, sizeof buf, "%.6f", pooled[i]);
            out += buf;
        }
        out += "]}";
        res.set_content(out, "application/json");
    });
    fprintf(stderr, "probe server ready on %d\n", port);
        srv.Get("/graphnames", [&](const httplib::Request & req, httplib::Response & res) {
        std::string out = "[";
        bool first = true;
        for (const auto & nm : g_allnames) {
            if (!first) out += ",";
            out += "\"" + nm + "\"";
            first = false;
        }
        out += "]";
        res.set_content(out, "application/json");
    });

    srv.listen("127.0.0.1", port);
    return 0;
}
