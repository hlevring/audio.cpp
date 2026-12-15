#pragma once

#include "engine/community_models/fusealign/words.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// FuseAlign (Zyphra's reproduction of Descript's FuseAlign) with the Dia byte-level text encoder: a word-level
// forced aligner. Port of Zyphra's ggml implementation (fusealign-multilingual ggml/src/model.cpp at 83b4c3bc), which
// mirrors fusealign_hub/model.py, text_encoder.py and FuseAlignAligner._forward_group for a one-clip batch.
namespace engine::community_models::fusealign {

inline constexpr int kSampleRate = 16000;

// fusealign.* GGUF metadata.
struct FuseAlignHParams {
    int64_t dim = 0;
    int64_t n_layers = 0;
    int64_t n_heads = 0;
    int64_t ffn_dim = 0;
    int64_t feat_dim = 0;
    int64_t patch_window = 0;  // samples per audio patch
    int64_t patch_hop = 0;     // samples between audio patches
    int64_t n_upsample = 0;    // refinement-head doublings of the patch rate
    int64_t text_dim = 0;
    float rope_theta = 0.0F;
    float presence_threshold = 0.0F;
    int64_t max_text_bytes = 0;  // longest single-forward transcript (UTF-8 bytes, words joined by spaces)
    float max_seconds = 0.0F;    // longest single-forward clip

    // Samples per output frame of the start/end heads (16 at 16 kHz: a 1 ms grid).
    [[nodiscard]] int64_t output_hop() const { return patch_hop >> n_upsample; }
};

// dia.* GGUF metadata (the Dia text encoder from nari-labs/Dia-1.6B-0626).
struct DiaHParams {
    int64_t hidden = 0;
    int64_t n_layers = 0;
    int64_t n_heads = 0;
    int64_t head_dim = 0;
    int64_t intermediate = 0;
    int64_t vocab = 0;
    int64_t max_positions = 0;
    float norm_eps = 0.0F;
    float rope_theta = 0.0F;
};

struct FuseAlignAssets {
    assets::ResourceBundle resources;
    FuseAlignHParams hparams;
    DiaHParams dia;
    std::shared_ptr<const assets::TensorSource> weights;
};

// Loads a fusealign-gguf/1 checkpoint (Zyphra/fusealign on Hugging Face) and validates its hyperparameters.
std::shared_ptr<const FuseAlignAssets> load_fusealign_assets(const std::filesystem::path & model_root);

// Per word: the model's interval (nullopt when presence < threshold) and its presence probability.
struct FuseAlignPlacement {
    std::vector<std::optional<Interval>> intervals;
    std::vector<float> presence;
};

// The network on one backend. Weights upload on construction; each forward builds a graph for its clip and
// transcript sizes and reuses the graph scratch buffers of earlier forwards.
class FuseAlignRuntime {
public:
    FuseAlignRuntime(
        std::shared_ptr<const FuseAlignAssets> assets,
        core::ExecutionContext & execution,
        assets::TensorStorageType matrix_storage_type);
    ~FuseAlignRuntime();
    FuseAlignRuntime(const FuseAlignRuntime &) = delete;
    FuseAlignRuntime & operator=(const FuseAlignRuntime &) = delete;

    // One forward over a 16 kHz mono clip (patch_window to max_seconds long) and its words (non-empty, no
    // whitespace, at most max_text_bytes joined by spaces). Intervals are in seconds from the clip start.
    FuseAlignPlacement forward(
        const std::vector<float> & wav16k,
        const std::vector<std::string> & words,
        float presence_threshold);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::fusealign
