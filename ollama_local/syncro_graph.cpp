#include "models.h"

void llama_model_syncro::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
    ml.get_key("syncro.stage_count", hparams.syncro_stages);
    ml.get_key("syncro.direct_context", hparams.syncro_direct_context);
    ml.get_key("syncro.shared_expert", hparams.syncro_shared_expert);

    if (hparams.syncro_stages < 1 || hparams.syncro_stages > hparams.n_layer() ||
            (hparams.syncro_shared_expert && hparams.n_expert == 0)) {
        throw std::runtime_error("invalid Syncro topology");
    }
}

void llama_model_syncro::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_norm   = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output_norm_b = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "bias"),   {n_embd}, 0);
    output = tok_embd;

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];
        l.attn_norm   = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        l.attn_norm_b = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "bias", i),   {n_embd}, 0);
        create_tensor_qkv(l, i, n_embd, n_embd, n_embd_gqa, n_embd_gqa, 0);
        l.wo   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        l.wo_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", i),   {n_embd}, 0);

        l.ffn_norm   = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        l.ffn_norm_b = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias", i),   {n_embd}, 0);
        if (n_expert == 0) {
            l.ffn_up     = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i),   {n_embd, n_ff}, 0);
            l.ffn_up_b   = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", i),     {n_ff}, 0);
            l.ffn_down   = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            l.ffn_down_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", i),   {n_embd}, 0);
        } else {
            l.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
            l.ffn_gate_inp_b  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "bias", i),   {n_expert}, 0);
            l.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", i),  {n_embd, n_ff, n_expert}, 0);
            l.ffn_up_exps_b   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "bias", i),    {n_ff, n_expert}, 0);
            l.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff, n_embd, n_expert}, 0);
            l.ffn_down_exps_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "bias", i),   {n_embd, n_expert}, 0);

            if (hparams.syncro_shared_expert) {
                l.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i),   {n_embd, 2*n_embd}, 0);
                l.syncro_up_shexp_b  = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "bias", i),     {2*n_embd}, 0);
                l.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {2*n_embd, n_embd}, 0);
                l.syncro_down_shexp_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "bias", i),   {n_embd}, 0);
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_syncro::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_syncro::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t head_dim = hparams.n_embd_head_k();
    const int blocks_per_stage = n_layer / hparams.syncro_stages;
    const int extra = n_layer % hparams.syncro_stages;
    int stage = 0;
    int boundary = blocks_per_stage + (extra > 0);

    auto * embeddings = build_inp_embd(model.tok_embd);
    auto * h = embeddings;
    auto * positions = build_inp_pos();
    auto * attention = build_attn_inp_kv();
    auto * output_ids = build_inp_out_ids();

    for (int i = 0; i < n_layer; ++i) {
        const auto & l = model.layers[i];
        if (i == boundary) {
            ++stage;
            boundary += blocks_per_stage + (stage < extra);
            if (hparams.syncro_direct_context) {
                h = ggml_add(ctx0, h, ggml_scale(ctx0, embeddings, 0.5f));
            }
        }
        auto * norm = build_norm(h, l.attn_norm, l.attn_norm_b, LLM_NORM, i);
        auto [q, k, v] = build_qkv(l, norm, head_dim, n_head, n_head_kv, i);
        q = build_rope(q, positions, i);
        k = build_rope(k, positions, i);
        auto * a = build_attn(attention, l.wo, l.wo_b, l.wo_s, q, k, v,
                             nullptr, nullptr, nullptr, 1.0f / sqrtf(float(head_dim)), i);
        if (i == n_layer - 1 && output_ids) {
            a = ggml_get_rows(ctx0, a, output_ids);
            h = ggml_get_rows(ctx0, h, output_ids);
        }
        h = ggml_add(ctx0, h, a);

        norm = build_norm(h, l.ffn_norm, l.ffn_norm_b, LLM_NORM, i);
        auto dense = [&](ggml_tensor * up, ggml_tensor * up_b, ggml_tensor * down, ggml_tensor * down_b) {
            return build_ffn(norm, up, up_b, nullptr, nullptr, nullptr, nullptr,
                             down, down_b, nullptr, nullptr, LLM_FFN_GELU_ERF, LLM_FFN_SEQ, i);
        };
        ggml_tensor * f;
        if (n_expert == 0) {
            f = dense(l.ffn_up, l.ffn_up_b, l.ffn_down, l.ffn_down_b);
        } else {
            f = build_moe_ffn(norm, l.ffn_gate_inp, l.ffn_gate_inp_b,
                              l.ffn_up_exps, l.ffn_up_exps_b, nullptr, nullptr,
                              l.ffn_down_exps, l.ffn_down_exps_b, nullptr,
                              n_expert, hparams.n_expert_used(i), LLM_FFN_GELU_ERF, true, 1.0f,
                              LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, i);
            if (hparams.syncro_shared_expert) {
                f = ggml_add(ctx0, f, dense(l.ffn_up_shexp, l.syncro_up_shexp_b,
                                          l.ffn_down_shexp, l.syncro_down_shexp_b));
            }
        }
        h = ggml_add(ctx0, h, f);
        cb(h, "l_out", i);
    }

    auto * norm = build_norm(h, model.output_norm, model.output_norm_b, LLM_NORM, -1);
    res->t_embd = norm;
    res->t_logits = build_lora_mm(model.output, norm);
    cb(res->t_logits, "result_output", -1);
}
