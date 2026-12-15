// FuseAlign + Dia text encoder graph. Port of Zyphra's ggml implementation (fusealign-multilingual
// ggml/src/model.cpp at 83b4c3bc, Apache-2.0) on audio.cpp's weight store and prepared graphs.
//
// Precision follows the reference's CPU path on every backend: the Dia stack runs with bf16-rounded RoPE tables and
// its output rounded to bf16 (Python runs Dia in bf16 on every device); FuseAlign runs in fp32. Zyphra's GPU mode,
// which also rounds FuseAlign weights and tables as CUDA bf16 autocast does, is not ported: on Vulkan it gave the
// same alignment scores as fp32. Quantized matrices (Q8_0) stay quantized as stored.

#include "engine/community_models/fusealign/model.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::fusealign {
namespace {

using Clock = std::chrono::steady_clock;
using core::TensorValue;

// RefinementHead: ConvTranspose1d(kernel 4, stride 2, padding 1), then Conv1d(kernel 5, padding 2).
constexpr int kUpKernel = 4;
constexpr int kUpStride = 2;
constexpr int kUpPad = 1;
constexpr int kSmoothKernel = 5;
constexpr int kSmoothPad = 2;
// FuseAlign RMSNorm epsilon (model.py RMSNorm default) and the _standardize epsilon.
constexpr float kNormEps = 1e-6F;
constexpr float kStdEps = 1e-5F;
// The transcript as Dia reads it: bytes after a two-token prefix, words joined by spaces.
constexpr int32_t kPrefixIds[2] = {1, 32};
constexpr int32_t kSpaceId = 32;
constexpr size_t kGraphNodes = 8192;
constexpr size_t kWeightContextBytes = 2 * 1024 * 1024;

// Round to the nearest bf16 (ties to even), as torch's .to(torch.bfloat16).
float round_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return x;  // NaN
    }
    u = (u + 0x7fffU + ((u >> 16) & 1U)) & 0xffff0000U;
    float y = 0.0F;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

struct Block {
    TensorValue attn_norm, qkv, out, ffn_norm, w1, w2, w3;
};

struct DiaLayer {
    TensorValue pre_norm, q, k, v, o, post_norm, gate_up, down;
};

struct Head {
    TensorValue in_w, in_b;                 // Conv1d(dim, feat, 1): [feat, dim]
    std::vector<TensorValue> up_w, up_b;    // ConvTranspose1d, rearranged to [K * feat, feat] (ne0 = input channel)
    TensorValue smooth_w, smooth_b;         // Conv1d(feat, feat, 5): [feat, feat, 5]
    TensorValue out_w, out_b;               // Conv1d(feat, feat, 1): [feat, feat]
};

struct Mlp {
    TensorValue w0, b0, w2, b2;
};

struct Weights {
    TensorValue audio_patch_w, audio_patch_b, text_proj_w, text_proj_b, mod_emb, final_norm;
    std::vector<Block> blocks;
    Head start_head, end_head;
    Mlp start_mlp, end_mlp, presence_mlp;
    TensorValue dia_embedding, dia_norm;
    std::vector<DiaLayer> dia_layers;
};

Weights load_weights(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const FuseAlignHParams & hp,
    const DiaHParams & dia,
    assets::TensorStorageType matrix_type) {
    const int64_t dim = hp.dim;
    const int64_t feat = hp.feat_dim;
    const int64_t hidden = dia.hidden;
    const int64_t heads_width = dia.n_heads * dia.head_dim;
    const auto f32 = assets::TensorStorageType::F32;
    auto matrix = [&](const std::string & name, int64_t out, int64_t in) {
        return store.load_tensor(source, name, matrix_type, {out, in});
    };
    auto vector = [&](const std::string & name, int64_t n) { return store.load_f32_tensor(source, name, {n}); };
    // Conv1d(kernel 1) weights [out, in, 1] as [out, in].
    auto pointwise = [&](const std::string & name, int64_t out, int64_t in) {
        return store.load_tensor_as_shape(source, name, f32, {out, in, 1}, core::TensorShape::from_dims({out, in}));
    };

    Weights w;
    w.audio_patch_w = store.load_tensor_as_shape(
        source, "model.audio_patch.weight", matrix_type, {dim, 1, hp.patch_window},
        core::TensorShape::from_dims({dim, hp.patch_window}));
    w.audio_patch_b = vector("model.audio_patch.bias", dim);
    w.text_proj_w = matrix("model.text_proj.weight", dim, hp.text_dim);
    w.text_proj_b = vector("model.text_proj.bias", dim);
    w.mod_emb = store.load_f32_tensor(source, "model.mod_emb", {2, dim});
    for (int64_t i = 0; i < hp.n_layers; ++i) {
        const std::string p = "model.blocks." + std::to_string(i) + ".";
        Block block;
        block.attn_norm = vector(p + "attn_norm.weight", dim);
        block.qkv = matrix(p + "attn.qkv.weight", 3 * dim, dim);
        block.out = matrix(p + "attn.out.weight", dim, dim);
        block.ffn_norm = vector(p + "ffn_norm.weight", dim);
        block.w1 = matrix(p + "ffn.w1.weight", hp.ffn_dim, dim);
        block.w3 = matrix(p + "ffn.w3.weight", hp.ffn_dim, dim);
        block.w2 = matrix(p + "ffn.w2.weight", dim, hp.ffn_dim);
        w.blocks.push_back(std::move(block));
    }
    w.final_norm = vector("model.final_norm.weight", dim);
    for (Head * head : {&w.start_head, &w.end_head}) {
        const std::string p = std::string("model.") + (head == &w.start_head ? "start" : "end") + "_refinement.";
        head->in_w = pointwise(p + "0.weight", feat, dim);
        head->in_b = vector(p + "0.bias", feat);
        for (int64_t i = 0; i < hp.n_upsample; ++i) {
            const std::string name = p + std::to_string(1 + 2 * i) + ".weight";
            // torch [in, out, k] -> [k * out, in]: the columns mul_mat feeds col2im_1d.
            const auto values = source.require_f32(name, {feat, feat, kUpKernel});
            const int64_t rows = kUpKernel * feat;
            std::vector<float> moved(values.size());
            for (int64_t ic = 0; ic < feat; ++ic) {
                for (int64_t r = 0; r < rows; ++r) {
                    moved[static_cast<size_t>(r * feat + ic)] = values[static_cast<size_t>(ic * rows + r)];
                }
            }
            head->up_w.push_back(store.make_f32(core::TensorShape::from_dims({rows, feat}), std::move(moved)));
            head->up_b.push_back(vector(p + std::to_string(1 + 2 * i) + ".bias", feat));
        }
        const std::string smooth = p + std::to_string(1 + 2 * hp.n_upsample);
        head->smooth_w = store.load_f32_tensor(source, smooth + ".weight", {feat, feat, kSmoothKernel});
        head->smooth_b = vector(smooth + ".bias", feat);
        const std::string out = p + std::to_string(3 + 2 * hp.n_upsample);
        head->out_w = pointwise(out + ".weight", feat, feat);
        head->out_b = vector(out + ".bias", feat);
    }
    for (Mlp * mlp : {&w.start_mlp, &w.end_mlp, &w.presence_mlp}) {
        const char * name = mlp == &w.start_mlp ? "start" : mlp == &w.end_mlp ? "end" : "presence";
        const std::string p = std::string("model.") + name + "_mlp.";
        const int64_t out = mlp == &w.presence_mlp ? 1 : feat;
        mlp->w0 = store.load_f32_tensor(source, p + "0.weight", {dim, dim});
        mlp->b0 = vector(p + "0.bias", dim);
        // A GGUF without exact shapes reports the presence head's [1, dim] as [dim]; mul_mat takes either.
        const std::string w2 = p + "2.weight";
        const bool flat = out == 1 && source.require_metadata(w2).shape == std::vector<int64_t>{dim};
        mlp->w2 = flat ? store.load_f32_tensor(source, w2, {dim}) : store.load_f32_tensor(source, w2, {out, dim});
        mlp->b2 = vector(p + "2.bias", out);
    }
    // Dia keeps its bf16 embedding and norms; the reference widens them to fp32 for the graph.
    w.dia_embedding = store.load_f32_tensor(source, "text_encoder.embedding.weight", {dia.vocab, hidden});
    w.dia_norm = vector("text_encoder.norm.weight", hidden);
    for (int64_t i = 0; i < dia.n_layers; ++i) {
        const std::string p = "text_encoder.layers." + std::to_string(i) + ".";
        DiaLayer layer;
        layer.pre_norm = vector(p + "pre_sa_norm.weight", hidden);
        layer.q = matrix(p + "self_attention.q_proj.weight", heads_width, hidden);
        layer.k = matrix(p + "self_attention.k_proj.weight", heads_width, hidden);
        layer.v = matrix(p + "self_attention.v_proj.weight", heads_width, hidden);
        layer.o = matrix(p + "self_attention.o_proj.weight", hidden, heads_width);
        layer.post_norm = vector(p + "post_sa_norm.weight", hidden);
        layer.gate_up = matrix(p + "mlp.gate_up_proj.weight", 2 * dia.intermediate, hidden);
        layer.down = matrix(p + "mlp.down_proj.weight", hidden, dia.intermediate);
        w.dia_layers.push_back(std::move(layer));
    }
    store.upload();
    return w;
}

// x * cos + rotate_half(x) * sin over ne0 = head_dim, with sin's first half negated (rotate_half = cat(-x2, x1)).
ggml_tensor * rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * cos, ggml_tensor * sin_signed) {
    const int64_t half = x->ne[0] / 2;
    ggml_tensor * x1 = ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
    ggml_tensor * x2 = ggml_view_3d(ctx, x, half, x->ne[1], x->ne[2], x->nb[1], x->nb[2], half * x->nb[0]);
    ggml_tensor * rotated = ggml_concat(ctx, x2, x1, 0);
    return ggml_add(ctx, ggml_mul(ctx, x, cos), ggml_mul(ctx, rotated, sin_signed));
}

// Full softmax attention, no mask. q, k, v: [head_dim, n_heads, n]. Returns [head_dim * n_heads, n].
ggml_tensor * attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, float scale) {
    const int64_t hd = q->ne[0];
    const int64_t nh = q->ne[1];
    const int64_t n = q->ne[2];
    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);                  // [hd, n, nh]
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3);                  // [hd, n, nh]
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [n, hd, nh]
    ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);                          // [n_k, n_q, nh]
    kq = ggml_soft_max_ext(ctx, kq, nullptr, scale, 0.0F);
    ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                         // [hd, n_q, nh]
    kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));              // [hd, nh, n_q]
    return ggml_reshape_2d(ctx, kqv, hd * nh, n);
}

// ConvTranspose1d(kernel 4, stride 2, padding 1) from mul_mat columns [4 * oc, t] (row oc * 4 + k) to [2t, oc], for
// backends without COL2IM_1D (the CPU backend). As ggml_col2im_1d sums them, output frame 2m is tap 1 of frame m
// plus tap 3 of frame m - 1, and frame 2m + 1 is tap 2 of frame m plus tap 0 of frame m + 1; a sum of two terms
// rounds the same in either order, so the result is the one col2im gives.
ggml_tensor * transposed_conv_k4_s2_p1(ggml_context * ctx, ggml_tensor * cols, int64_t oc) {
    static_assert(kUpKernel == 4 && kUpStride == 2 && kUpPad == 1, "decomposition is for kernel 4, stride 2, padding 1");
    const int64_t t = cols->ne[1];
    auto tap = [&](int64_t k) {  // [t, oc], time along ne0
        ggml_tensor * v = ggml_view_3d(ctx, cols, 1, oc, t, kUpKernel * cols->nb[0], cols->nb[1],
                                       static_cast<size_t>(k) * cols->nb[0]);
        return ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, v), oc, t)));
    };
    ggml_tensor * tap0 = tap(0);
    ggml_tensor * tap1 = tap(1);
    ggml_tensor * tap2 = tap(2);
    ggml_tensor * tap3 = tap(3);
    auto frames = [&](ggml_tensor * x, int64_t first, int64_t n) {
        return ggml_view_2d(ctx, x, n, oc, x->nb[1], static_cast<size_t>(first) * x->nb[0]);
    };
    ggml_tensor * even = tap1;
    ggml_tensor * odd = tap2;
    if (t > 1) {
        even = ggml_concat(ctx, frames(tap1, 0, 1), ggml_add(ctx, frames(tap1, 1, t - 1), frames(tap3, 0, t - 1)), 0);
        odd = ggml_concat(ctx, ggml_add(ctx, frames(tap2, 0, t - 1), frames(tap0, 1, t - 1)), frames(tap2, t - 1, 1), 0);
    }
    ggml_tensor * pairs = ggml_concat(ctx, ggml_reshape_3d(ctx, even, 1, t, oc), ggml_reshape_3d(ctx, odd, 1, t, oc), 0);
    return ggml_reshape_2d(ctx, pairs, 2 * t, oc);  // [2t, oc]
}

// RoPE tables, ne [head_dim, 1, n]: cos, and sin with its first half negated.
void rope_tables(
    const std::vector<float> & positions,
    const std::vector<float> & inv_freq,
    bool round,
    std::vector<float> & cos,
    std::vector<float> & sin) {
    const size_t half = inv_freq.size();
    const size_t head_dim = 2 * half;
    cos.resize(positions.size() * head_dim);
    sin.resize(positions.size() * head_dim);
    for (size_t p = 0; p < positions.size(); ++p) {
        for (size_t i = 0; i < head_dim; ++i) {
            const float angle = positions[p] * inv_freq[i % half];
            float c = std::cos(angle);
            float s = std::sin(angle);
            if (round) {
                c = round_bf16(c);
                s = round_bf16(s);
            }
            cos[p * head_dim + i] = c;
            sin[p * head_dim + i] = i < half ? -s : s;
        }
    }
}

}  // namespace

struct FuseAlignRuntime::Impl {
    Impl(std::shared_ptr<const FuseAlignAssets> assets_in, core::ExecutionContext & execution_in,
         assets::TensorStorageType matrix_type)
        : assets(std::move(assets_in)),
          execution(execution_in),
          store(execution_in.backend(), execution_in.backend_type(), "fusealign.weights", kWeightContextBytes),
          graph(execution_in, core::PreparedGraphConfig{
              "fusealign.forward",
              ggml_graph_overhead_custom(kGraphNodes, false) + 2 * kGraphNodes * ggml_tensor_overhead(),
              kGraphNodes}) {
        if (assets == nullptr || assets->weights == nullptr) {
            throw std::runtime_error("FuseAlign runtime requires loaded assets");
        }
        const auto & hp = assets->hparams;
        const auto & dia = assets->dia;
        weights = load_weights(store, *assets->weights, hp, dia, matrix_type);
        // RotaryEmbedding (model.py): theta ** (-arange(0, hd, 2) / hd) in fp32.
        const int64_t fa_head_dim = hp.dim / hp.n_heads;
        for (int64_t i = 0; i < fa_head_dim / 2; ++i) {
            const float exponent = -static_cast<float>(2 * i) / static_cast<float>(fa_head_dim);
            fa_inv_freq.push_back(static_cast<float>(std::pow(static_cast<double>(hp.rope_theta), static_cast<double>(exponent))));
        }
        // transformers' default RoPE: 1 / base ** (arange(0, hd, 2) / hd) in fp32.
        for (int64_t i = 0; i < dia.head_dim / 2; ++i) {
            const float exponent = static_cast<float>(2 * i) / static_cast<float>(dia.head_dim);
            dia_inv_freq.push_back(1.0F / static_cast<float>(std::pow(static_cast<double>(dia.rope_theta), static_cast<double>(exponent))));
        }
    }

    FuseAlignPlacement forward(const std::vector<float> & wav, const std::vector<std::string> & words, float threshold);

    std::shared_ptr<const FuseAlignAssets> assets;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    Weights weights;
    std::vector<float> fa_inv_freq;
    std::vector<float> dia_inv_freq;
    core::PreparedGraph graph;
    bool graph_built = false;
};

FuseAlignPlacement FuseAlignRuntime::Impl::forward(
    const std::vector<float> & wav, const std::vector<std::string> & words, float threshold) {
    FuseAlignPlacement result;
    if (words.empty()) {
        return result;  // _forward_batch: an item without words gets no forward
    }
    const auto & hp = assets->hparams;
    const auto & dia = assets->dia;
    const size_t n_samples = wav.size();
    if (n_samples < static_cast<size_t>(hp.patch_window)) {
        throw std::invalid_argument("FuseAlign: the clip must contain at least one complete audio patch");
    }
    // Transcript bytes and word spans (excluding the two-token prefix).
    std::vector<int32_t> ids(std::begin(kPrefixIds), std::end(kPrefixIds));
    std::vector<std::pair<int64_t, int64_t>> spans;
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i].empty()) {
            throw std::invalid_argument("FuseAlign: words must be non-empty");
        }
        if (i > 0) {
            ids.push_back(kSpaceId);
        }
        const int64_t start = static_cast<int64_t>(ids.size()) - 2;
        for (const unsigned char c : words[i]) {
            ids.push_back(c);
        }
        spans.emplace_back(start, static_cast<int64_t>(ids.size()) - 2);
    }
    const int64_t T = static_cast<int64_t>(ids.size()) - 2;
    if (T > hp.max_text_bytes) {
        throw std::invalid_argument("FuseAlign: transcripts over " + std::to_string(hp.max_text_bytes) +
                                    " UTF-8 bytes need splitting into shorter segments");
    }
    const int64_t W = static_cast<int64_t>(words.size());
    const int64_t L = T + 2;
    const int64_t A = static_cast<int64_t>((n_samples - static_cast<size_t>(hp.patch_window)) / static_cast<size_t>(hp.patch_hop)) + 1;
    const int64_t N = A + T;
    const int64_t dim = hp.dim;
    const int64_t n_heads = hp.n_heads;
    const int64_t head_dim = dim / n_heads;
    const int64_t feat = hp.feat_dim;

    const auto host_start = Clock::now();
    // FuseAlign._standardize in fp32 (sums accumulated in double, then rounded as torch's fp32 reductions are).
    std::vector<float> standardized(n_samples);
    {
        double sum = 0.0;
        for (const float x : wav) {
            sum += x;
        }
        const auto count = static_cast<float>(n_samples);
        const float mean = static_cast<float>(sum) / count;
        double sq = 0.0;
        for (size_t i = 0; i < n_samples; ++i) {
            standardized[i] = wav[i] - mean;
            sq += static_cast<double>(standardized[i]) * standardized[i];
        }
        const float denom = std::sqrt(static_cast<float>(sq) / count) + kStdEps;
        for (float & x : standardized) {
            x /= denom;
        }
    }
    std::vector<float> frames(static_cast<size_t>(hp.patch_window * A));
    for (int64_t a = 0; a < A; ++a) {
        std::memcpy(&frames[static_cast<size_t>(a * hp.patch_window)], &standardized[static_cast<size_t>(a * hp.patch_hop)],
                    static_cast<size_t>(hp.patch_window) * sizeof(float));
    }
    std::vector<float> positions(static_cast<size_t>(L));
    for (int64_t i = 0; i < L; ++i) {
        positions[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    std::vector<float> dia_cos;
    std::vector<float> dia_sin;
    rope_tables(positions, dia_inv_freq, true, dia_cos, dia_sin);
    // Audio patches at their index; text bytes spread over the same span (fractional positions).
    positions.resize(static_cast<size_t>(N));
    const float text_scale = static_cast<float>(A) / static_cast<float>(std::max<int64_t>(T - 1, 1));
    for (int64_t a = 0; a < A; ++a) {
        positions[static_cast<size_t>(a)] = static_cast<float>(a);
    }
    for (int64_t j = 0; j < T; ++j) {
        positions[static_cast<size_t>(A + j)] = static_cast<float>(j) * text_scale;
    }
    std::vector<float> fa_cos;
    std::vector<float> fa_sin;
    rope_tables(positions, fa_inv_freq, false, fa_cos, fa_sin);
    // Mean pooling over each word's bytes, ne [T, W].
    std::vector<float> pooling(static_cast<size_t>(T * W), 0.0F);
    for (int64_t w = 0; w < W; ++w) {
        const auto [first, last] = spans[static_cast<size_t>(w)];
        const float value = 1.0F / static_cast<float>(std::max<int64_t>(last - first, 1));
        for (int64_t j = first; j < last; ++j) {
            pooling[static_cast<size_t>(w * T + j)] = value;
        }
    }
    debug::timing_log_scalar("fusealign.host_inputs_ms", debug::elapsed_ms(host_start, Clock::now()));

    const auto build_start = Clock::now();
    if (graph_built) {
        graph.reset();
    }
    graph_built = true;
    ggml_context * ctx = graph.build_context().ggml;
    auto input = [&](ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
        ggml_set_input(t);
        return t;
    };
    ggml_tensor * in_ids = input(GGML_TYPE_I32, L, 1, 1);
    ggml_tensor * in_dia_cos = input(GGML_TYPE_F32, dia.head_dim, 1, L);
    ggml_tensor * in_dia_sin = input(GGML_TYPE_F32, dia.head_dim, 1, L);
    ggml_tensor * in_frames = input(GGML_TYPE_F32, hp.patch_window, A, 1);
    ggml_tensor * in_fa_cos = input(GGML_TYPE_F32, head_dim, 1, N);
    ggml_tensor * in_fa_sin = input(GGML_TYPE_F32, head_dim, 1, N);
    ggml_tensor * in_pool = input(GGML_TYPE_F32, T, W, 1);
    const auto & w = weights;

    // Dia text encoder.
    auto dia_rms_norm = [&](ggml_tensor * t, const TensorValue & weight) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, t, dia.norm_eps), weight.tensor);
    };
    ggml_tensor * x = ggml_get_rows(ctx, w.dia_embedding.tensor, in_ids);  // [D, L]
    for (const DiaLayer & layer : w.dia_layers) {
        ggml_tensor * h = dia_rms_norm(x, layer.pre_norm);
        ggml_tensor * q = rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.q.tensor, h), dia.head_dim, dia.n_heads, L),
                               in_dia_cos, in_dia_sin);
        ggml_tensor * k = rope(ctx, ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.k.tensor, h), dia.head_dim, dia.n_heads, L),
                               in_dia_cos, in_dia_sin);
        ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, layer.v.tensor, h), dia.head_dim, dia.n_heads, L);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, layer.o.tensor, attention(ctx, q, k, v, 1.0F)));  // Dia: scaling 1
        h = dia_rms_norm(x, layer.post_norm);
        ggml_tensor * gate_up = ggml_mul_mat(ctx, layer.gate_up.tensor, h);  // [2 * inter, L]: gate, then up
        // Unary ops need contiguous rows on some backends (Vulkan here); the copy changes no values.
        ggml_tensor * gate = ggml_cont(ctx, ggml_view_2d(ctx, gate_up, dia.intermediate, L, gate_up->nb[1], 0));
        ggml_tensor * up = ggml_view_2d(ctx, gate_up, dia.intermediate, L, gate_up->nb[1],
                                        static_cast<size_t>(dia.intermediate) * gate_up->nb[0]);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, layer.down.tensor, ggml_mul(ctx, up, ggml_silu(ctx, gate))));
    }
    x = dia_rms_norm(x, w.dia_norm);
    // The encoder's bf16 output: the fused rounding op where the backend has it (CPU, CUDA, Vulkan, Metal), else a
    // bf16 copy round trip; a backend with neither keeps the fp32 value.
    ggml_tensor * rounded = ggml_round_bf16(ctx, x);
    bool bf16_rounding = ggml_backend_supports_op(execution.backend(), rounded);
    if (!bf16_rounding) {
        ggml_tensor * to_bf16 = ggml_cast(ctx, x, GGML_TYPE_BF16);
        rounded = ggml_cast(ctx, to_bf16, GGML_TYPE_F32);
        bf16_rounding = ggml_backend_supports_op(execution.backend(), to_bf16) &&
                        ggml_backend_supports_op(execution.backend(), rounded);
    }
    if (bf16_rounding) {
        x = rounded;
    }
    ggml_tensor * text_feats = ggml_view_2d(ctx, x, dia.hidden, T, x->nb[1], 2 * x->nb[1]);  // without the prefix

    // FuseAlign.
    ggml_tensor * audio = ggml_add(ctx, ggml_mul_mat(ctx, w.audio_patch_w.tensor, in_frames), w.audio_patch_b.tensor);
    audio = ggml_add(ctx, audio, ggml_view_1d(ctx, w.mod_emb.tensor, dim, 0));  // [dim, A]
    ggml_tensor * text = ggml_add(ctx, ggml_mul_mat(ctx, w.text_proj_w.tensor, text_feats), w.text_proj_b.tensor);
    text = ggml_add(ctx, text, ggml_view_1d(ctx, w.mod_emb.tensor, dim, w.mod_emb.tensor->nb[1]));  // [dim, T]
    x = ggml_concat(ctx, audio, text, 1);  // [dim, N]
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    for (const Block & block : w.blocks) {
        ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, x, kNormEps), block.attn_norm.tensor);
        ggml_tensor * qkv = ggml_mul_mat(ctx, block.qkv.tensor, h);  // [3 * dim, N]: q, k, v, each [hd, nh]
        auto part = [&](int i) {
            return ggml_view_3d(ctx, qkv, head_dim, n_heads, N, static_cast<size_t>(head_dim) * qkv->nb[0], qkv->nb[1],
                                static_cast<size_t>(i * dim) * qkv->nb[0]);
        };
        ggml_tensor * q = rope(ctx, part(0), in_fa_cos, in_fa_sin);
        ggml_tensor * k = rope(ctx, part(1), in_fa_cos, in_fa_sin);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, block.out.tensor, attention(ctx, q, k, part(2), scale)));
        h = ggml_mul(ctx, ggml_rms_norm(ctx, x, kNormEps), block.ffn_norm.tensor);
        ggml_tensor * gated = ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, block.w1.tensor, h)),
                                       ggml_mul_mat(ctx, block.w3.tensor, h));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, block.w2.tensor, gated));
    }
    x = ggml_mul(ctx, ggml_rms_norm(ctx, x, kNormEps), w.final_norm.tensor);
    ggml_tensor * audio_out = ggml_view_2d(ctx, x, dim, A, x->nb[1], 0);
    ggml_tensor * text_out = ggml_view_2d(ctx, x, dim, T, x->nb[1], static_cast<size_t>(A) * x->nb[1]);

    // Word mean pooling, then the word MLPs.
    ggml_tensor * text_t = ggml_cont(ctx, ggml_transpose(ctx, text_out));  // [T, dim]
    ggml_tensor * word_vectors = ggml_mul_mat(ctx, text_t, in_pool);      // [dim, W]
    auto mlp = [&](const Mlp & m) {
        ggml_tensor * h = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, m.w0.tensor, word_vectors), m.b0.tensor));
        return ggml_add(ctx, ggml_mul_mat(ctx, m.w2.tensor, h), m.b2.tensor);
    };
    // RefinementHead. Every conv sees the whole clip, so the reference's per-sample length masking is a no-op.
    // COL2IM_1D runs on the GPU backends (as in the framework's ConvTranspose1d fast path); the CPU backend has none.
    const auto backend_type = execution.backend_type();
    const bool native_col2im = core::uses_ggml_cuda_or_hip_backend(backend_type) ||
                               backend_type == core::BackendType::Metal || backend_type == core::BackendType::Vulkan;
    auto refine = [&](const Head & head) {
        ggml_tensor * h = ggml_add(ctx, ggml_mul_mat(ctx, head.in_w.tensor, audio_out), head.in_b.tensor);  // [feat, A]
        for (size_t i = 0; i < head.up_w.size(); ++i) {
            if (i > 0) {
                h = ggml_cont(ctx, ggml_transpose(ctx, h));  // [feat, t]
            }
            ggml_tensor * cols = ggml_mul_mat(ctx, head.up_w[i].tensor, h);       // [K * feat, t]
            h = native_col2im ? ggml_col2im_1d(ctx, cols, kUpStride, static_cast<int>(feat), kUpPad)
                              : transposed_conv_k4_s2_p1(ctx, cols, feat);  // [2t, feat]
            h = ggml_gelu_erf(ctx, ggml_add(ctx, h, ggml_reshape_2d(ctx, head.up_b[i].tensor, 1, feat)));
        }
        // h: [F, feat] (time along ne0), the layout im2col reads.
        ggml_tensor * cols = ggml_im2col(ctx, head.smooth_w.tensor, h, 1, 0, kSmoothPad, 0, 1, 0, false,
                                         GGML_TYPE_F32);  // [5 * feat, F]
        ggml_tensor * smooth_w = ggml_reshape_2d(ctx, head.smooth_w.tensor, kSmoothKernel * feat, feat);
        h = ggml_gelu_erf(ctx, ggml_add(ctx, ggml_mul_mat(ctx, smooth_w, cols), head.smooth_b.tensor));  // [feat, F]
        return ggml_add(ctx, ggml_mul_mat(ctx, head.out_w.tensor, h), head.out_b.tensor);                // [feat, F]
    };
    ggml_tensor * start_idx = ggml_argmax(ctx, ggml_mul_mat(ctx, refine(w.start_head), mlp(w.start_mlp)));  // [W]
    ggml_tensor * end_idx = ggml_argmax(ctx, ggml_mul_mat(ctx, refine(w.end_head), mlp(w.end_mlp)));
    ggml_tensor * presence = mlp(w.presence_mlp);  // [1, W]
    for (ggml_tensor * out : {start_idx, end_idx, presence}) {
        ggml_set_output(out);
        ggml_build_forward_expand(graph.graph(), out);
    }
    graph.allocate();
    debug::timing_log_scalar("fusealign.graph_prepare_ms", debug::elapsed_ms(build_start, Clock::now()));
    debug::trace_log_scalar("fusealign.dia_bf16_rounding", bf16_rounding);
    debug::trace_log_scalar("fusealign.audio_patches", A);
    debug::trace_log_scalar("fusealign.text_bytes", T);
    debug::trace_log_scalar("fusealign.words", W);

    const auto compute_start = Clock::now();
    ggml_backend_tensor_set(in_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in_dia_cos, dia_cos.data(), 0, dia_cos.size() * sizeof(float));
    ggml_backend_tensor_set(in_dia_sin, dia_sin.data(), 0, dia_sin.size() * sizeof(float));
    ggml_backend_tensor_set(in_frames, frames.data(), 0, frames.size() * sizeof(float));
    ggml_backend_tensor_set(in_fa_cos, fa_cos.data(), 0, fa_cos.size() * sizeof(float));
    ggml_backend_tensor_set(in_fa_sin, fa_sin.data(), 0, fa_sin.size() * sizeof(float));
    ggml_backend_tensor_set(in_pool, pooling.data(), 0, pooling.size() * sizeof(float));
    graph.compute();
    std::vector<int32_t> start(static_cast<size_t>(W));
    std::vector<int32_t> end(static_cast<size_t>(W));
    std::vector<float> logits(static_cast<size_t>(W));
    ggml_backend_tensor_get(start_idx, start.data(), 0, start.size() * sizeof(int32_t));
    ggml_backend_tensor_get(end_idx, end.data(), 0, end.size() * sizeof(int32_t));
    ggml_backend_tensor_get(presence, logits.data(), 0, logits.size() * sizeof(float));
    debug::timing_log_scalar("fusealign.compute_ms", debug::elapsed_ms(compute_start, Clock::now()));

    // frame * hop / rate: one rounding of the exact time (the reference's frame / 1000 at a 1 ms grid).
    const auto seconds = [&](int32_t frame) {
        return static_cast<double>(static_cast<int64_t>(frame) * hp.output_hop()) / kSampleRate;
    };
    result.intervals.resize(static_cast<size_t>(W));
    result.presence.resize(static_cast<size_t>(W));
    for (size_t i = 0; i < static_cast<size_t>(W); ++i) {
        float p = 1.0F / (1.0F + std::exp(-logits[i]));
        if (std::isnan(p)) {
            p = 0.0F;
        }
        result.presence[i] = p;
        if (p >= threshold) {
            const int32_t s = start[i];
            const int32_t e = std::max(end[i], start[i]);
            result.intervals[i] = Interval(seconds(s), seconds(e));
        }
    }
    return result;
}

FuseAlignRuntime::FuseAlignRuntime(
    std::shared_ptr<const FuseAlignAssets> assets,
    core::ExecutionContext & execution,
    assets::TensorStorageType matrix_storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, matrix_storage_type)) {}

FuseAlignRuntime::~FuseAlignRuntime() = default;

FuseAlignPlacement FuseAlignRuntime::forward(
    const std::vector<float> & wav16k,
    const std::vector<std::string> & words,
    float presence_threshold) {
    return impl_->forward(wav16k, words, presence_threshold);
}

}  // namespace engine::community_models::fusealign
