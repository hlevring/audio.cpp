#pragma once

#include "engine/community_models/nyra_forced_aligner/model.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/modules/speech_encoders/wav2vec2_encoder.h"
#include "engine/framework/modules/speech_encoders/wavlm_encoder.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

inline constexpr int64_t kSampleRate = 16000;
inline constexpr int64_t kHopSamples = 320;
inline constexpr int64_t kReceptiveField = 400;
inline constexpr int64_t kWindowSamples = 30 * kSampleRate;
inline constexpr int64_t kWindowOverlapSamples = 1 * kSampleRate;

// torch.randn(n, generator=torch.Generator().manual_seed(seed)) on the CPU for
// n >= 16: MT19937 24-bit uniforms turned into normals by Box-Muller in blocks of 16.
std::vector<float> torch_randn(int64_t n, uint64_t seed);

// Frames the backbone returns for `samples` of 16 kHz audio in one pass.
int64_t backbone_frames(int64_t samples);

// Start samples of the 30 s windows (1 s overlap) covering `samples`.
std::vector<int64_t> window_starts(int64_t samples);

// Frame range [begin, end) kept from each window when the windows are joined
// on the global 20 ms grid; each overlap frame comes from the window it is
// more central in.
std::vector<std::pair<int64_t, int64_t>> stitch_ranges(
    const std::vector<int64_t> & starts,
    const std::vector<int64_t> & window_frames);

// (x - mean) / sqrt(var + 1e-7) over the window, in place.
void normalize_window(std::vector<float> & window);

// Stitched 20 ms backbone frames [frames, width] -> 10 ms frames through the
// model's feature chain, [target_frames, model.feature_dim]: linear x2
// upsampling (align_corners=False), length fitted to target_frames by
// truncation or repeating the last frame, then cmvn / linear ops. The first
// linear op runs on up to `threads` CPU threads. `lead_context` ([width]),
// when given, is the 20 ms frame before frames_20ms[0]: the first 10 ms frame
// then interpolates from it as if the sequence started earlier.
std::vector<float> project_features(
    const std::vector<float> & frames_20ms,
    int64_t frames,
    int64_t width,
    int64_t target_frames,
    const LanguageModel & model,
    int threads = 1,
    const float * lead_context = nullptr);

struct BackboneFrames {
    std::vector<float> values;  // [frames, width], layers concatenated in spec order
    int64_t frames = 0;
    int64_t width = 0;
    int64_t target_frames = 0;  // 10 ms frames of the recording
    std::vector<float> lead_context;  // [width]: last lead-pad frame, kept for FrontendSpec::upsample_with_pad
};

class BackboneFrontend {
public:
    BackboneFrontend(
        std::shared_ptr<const NyraForcedAlignerAssets> assets,
        core::BackendConfig backend,
        assets::TensorStorageType weight_storage_type);

    // Mono 16 kHz audio -> dithered, lead-padded, windowed backbone hidden
    // states stitched on the 20 ms grid with the lead-pad frames dropped.
    BackboneFrames compute(const std::vector<float> & mono_16k, const FrontendSpec & spec) const;

private:
    void load_encoder() const;

    std::shared_ptr<const NyraForcedAlignerAssets> assets_;
    core::BackendConfig backend_;
    assets::TensorStorageType weight_storage_type_;
    mutable std::unique_ptr<modules::Wav2Vec2EncoderRuntime> wav2vec2_;
    mutable std::unique_ptr<modules::WavlmEncoderComponent> wavlm_;
};

}  // namespace engine::community_models::nyra_forced_aligner
