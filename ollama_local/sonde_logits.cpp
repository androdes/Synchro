// Sonde du runner natif : tokenise, évalue le prompt et réutilise le KV-cache.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) {
        return 2;  // fichier GGUF, prompt, prochain token, fichier de logits F32
    }
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 3;
    }
    const auto * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> ids(std::strlen(argv[2]) + 4);
    int n = llama_tokenize(vocab, argv[2], std::strlen(argv[2]), ids.data(), ids.size(), true, false);
    if (n <= 0) {
        return 4;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 5;
    }
    auto * batch = llama_batch_ext_init(ctx);
    auto eval = [&](int count, int pos, const llama_token * tokens) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; ++i) {
            const llama_pos position = pos + i;
            const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
                    !llama_batch_ext_set_output_logits(batch, index, i == count - 1)) {
                return -1;
            }
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    };
    auto * fichier = std::fopen(argv[4], "wb");
    if (!fichier || eval(n, 0, ids.data()) != 0) {
        return 6;
    }
    const int taille = llama_vocab_n_tokens(vocab);
    if (std::fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), taille, fichier) != size_t(taille)) {
        return 7;
    }
    llama_token prochain = std::atoi(argv[3]);
    if (eval(1, n, &prochain) != 0 ||
            std::fwrite(llama_get_logits_ith(ctx, -1), sizeof(float), taille, fichier) != size_t(taille)) {
        return 8;
    }
    std::fclose(fichier);
    for (int i = 0; i < n; ++i) {
        std::printf("%d%c", ids[i], i+1 == n ? '\n' : ' ');
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
