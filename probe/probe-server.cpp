// rgf probe server: exposes per-layer input activations over http.
// this is the capture capability the write geometry needs - the exact probe
// signal the runtime validated, served as a simple json endpoint.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "llama.h"
#include "httplib.h"

static std::string json_escape(const std::string & s) {
    std::string out;
    for (char c : s) { if (c == '"') out += "\\\""; else out += c; }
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
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 2048;
    cparams.embeddings = true;
    cparams.n_threads = 8;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);

    httplib::Server srv;
    srv.Get("/probe", [&](const httplib::Request & req, httplib::Response & res) {
        if (!req.has_param("text") || !req.has_param("layer")) {
            res.status = 400;
            res.set_content("{\"error\":\"need text and layer\"}", "application/json");
            return;
        }
        std::string text = req.get_param_value("text");
        int layer = atoi(req.get_param_value("layer").c_str());
        // tokenize with bos
        int n_max = 2048;
        std::vector<llama_token> toks(n_max);
        int n = llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), n_max, true, true);
        if (n < 0) { res.status = 500; res.set_content("{\"error\":\"tokenize overflow\"}", "application/json"); return; }
        toks.resize(n);
        // enable capture for the requested layer
        llama_set_embeddings_layer_inp(ctx, (uint32_t) layer, true);
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_get_one(toks.data(), n);
        if (llama_decode(ctx, batch) != 0) {
            res.status = 500;
            res.set_content("{\"error\":\"decode failed\"}", "application/json");
            return;
        }
        float * emb = llama_get_embeddings_layer_inp(ctx, (uint32_t) layer);
        if (!emb) {
            res.status = 500;
            res.set_content("{\"error\":\"no capture for layer\"}", "application/json");
            return;
        }
        // layout: per-token rows of n_embd — pooled by default; pos=last returns
        // the activation at the final token position (the state that drives the
        // next generated token)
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
    srv.listen("127.0.0.1", port);
    return 0;
}
