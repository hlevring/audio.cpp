#include "engine/community_models/nyra_forced_aligner/frontend.h"

#include "parallel.h"

#include "engine/framework/debug/trace.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace engine::community_models::nyra_forced_aligner {

namespace {

constexpr double kPi = 3.14159265358979323846;

float uniform24(std::mt19937 & generator) {
    return static_cast<float>(generator() & ((1U << 24U) - 1U)) * (1.0F / static_cast<float>(1U << 24U));
}

void normal_fill_16(float * data) {
    for (int j = 0; j < 8; ++j) {
        const float u1 = 1.0F - data[j];
        const float u2 = data[j + 8];
        const float radius = std::sqrt(-2.0F * std::log(u1));
        const float theta = static_cast<float>(2.0F * kPi * static_cast<double>(u2));
        data[j] = radius * std::cos(theta);
        data[j + 8] = radius * std::sin(theta);
    }
}

}  // namespace

std::vector<float> torch_randn(int64_t n, uint64_t seed) {
    if (n < 16) {
        throw std::runtime_error("nyra forced aligner torch_randn reproduces torch's vectorised path only (n >= 16)");
    }
    std::vector<float> data(static_cast<size_t>(n));
    std::mt19937 generator(static_cast<uint32_t>(seed & 0xFFFFFFFFULL));
    for (auto & value : data) {
        value = uniform24(generator);
    }
    for (int64_t i = 0; i + 16 <= n; i += 16) {
        normal_fill_16(data.data() + i);
    }
    if (n % 16 != 0) {
        float * tail = data.data() + (n - 16);
        for (int j = 0; j < 16; ++j) {
            tail[j] = uniform24(generator);
        }
        normal_fill_16(tail);
    }
    return data;
}

int64_t backbone_frames(int64_t samples) {
    return samples < kReceptiveField ? 0 : (samples - kReceptiveField) / kHopSamples + 1;
}

std::vector<int64_t> window_starts(int64_t samples) {
    std::vector<int64_t> starts{0};
    while (starts.back() + kWindowSamples < samples) {
        starts.push_back(starts.back() + kWindowSamples - kWindowOverlapSamples);
    }
    return starts;
}

std::vector<std::pair<int64_t, int64_t>> stitch_ranges(
    const std::vector<int64_t> & starts,
    const std::vector<int64_t> & window_frames) {
    if (starts.size() != window_frames.size() || starts.empty()) {
        throw std::runtime_error("nyra forced aligner stitch needs one frame count per window");
    }
    if (starts.size() == 1) {
        return {{0, window_frames.front()}};
    }
    const int64_t full = backbone_frames(kWindowSamples);
    const auto seam = [full](int64_t left, int64_t right) {
        return (right / kHopSamples + left / kHopSamples + full) / 2;
    };
    std::vector<std::pair<int64_t, int64_t>> ranges;
    for (size_t i = 0; i < starts.size(); ++i) {
        const int64_t first = starts[i] / kHopSamples;
        const int64_t begin = i == 0 ? 0 : seam(starts[i - 1], starts[i]) - first;
        const int64_t end = i + 1 == starts.size() ? window_frames[i] : seam(starts[i], starts[i + 1]) - first;
        ranges.emplace_back(std::clamp<int64_t>(begin, 0, window_frames[i]),
                            std::clamp<int64_t>(end, 0, window_frames[i]));
    }
    return ranges;
}

void normalize_window(std::vector<float> & window) {
    if (window.empty()) {
        return;
    }
    double sum = 0.0;
    for (const float v : window) {
        sum += v;
    }
    const double mean = sum / static_cast<double>(window.size());
    double squares = 0.0;
    for (const float v : window) {
        const double centered = static_cast<double>(v) - mean;
        squares += centered * centered;
    }
    const float mean_f = static_cast<float>(mean);
    const float denom = std::sqrt(static_cast<float>(squares / static_cast<double>(window.size())) + 1.0e-7F);
    for (auto & v : window) {
        v = (v - mean_f) / denom;
    }
}

std::vector<float> project_features(
    const std::vector<float> & frames_20ms,
    int64_t frames,
    int64_t width,
    int64_t target_frames,
    const LanguageModel & model,
    int threads,
    const float * lead_context) {
    if (frames <= 0 || target_frames <= 0) {
        return {};
    }
    if (static_cast<int64_t>(frames_20ms.size()) != frames * width) {
        throw std::runtime_error("nyra forced aligner frame buffer size mismatch");
    }
    const int64_t upsampled = 2 * frames;
    // Row i of the 10 ms sequence: torch linear interpolation with
    // align_corners=False at scale 2, then repeated last row past the end.
    const auto make_row = [&](int64_t i, float * out) {
        const int64_t u = std::min(i, upsampled - 1);
        const float * a = nullptr;
        const float * b = nullptr;
        float wa = 1.0F;
        float wb = 0.0F;
        if (u == 0 && lead_context != nullptr) {
            a = lead_context;
            b = frames_20ms.data();
            wa = 0.25F;
            wb = 0.75F;
        } else if (u == 0) {
            a = b = frames_20ms.data();
        } else if (u % 2 == 0) {
            const int64_t k = u / 2;
            a = frames_20ms.data() + (k - 1) * width;
            b = frames_20ms.data() + k * width;
            wa = 0.25F;
            wb = 0.75F;
        } else {
            const int64_t k = u / 2;
            a = frames_20ms.data() + k * width;
            b = frames_20ms.data() + std::min(k + 1, frames - 1) * width;
            wa = 0.75F;
            wb = 0.25F;
        }
        for (int64_t d = 0; d < width; ++d) {
            out[d] = wa * a[d] + wb * b[d];
        }
    };

    const auto & chain = model.feature_chain;
    size_t op = 0;
    std::vector<float> shift(static_cast<size_t>(width), 0.0F);
    std::vector<float> scale(static_cast<size_t>(width), 1.0F);
    bool normalized = false;
    if (op < chain.size() && chain[op].kind == ChainOp::Kind::Cmvn) {
        std::vector<double> sum(static_cast<size_t>(width), 0.0);
        std::vector<float> row(static_cast<size_t>(width));
        for (int64_t i = 0; i < target_frames; ++i) {
            make_row(i, row.data());
            for (int64_t d = 0; d < width; ++d) {
                sum[static_cast<size_t>(d)] += row[static_cast<size_t>(d)];
            }
        }
        std::vector<double> squares(static_cast<size_t>(width), 0.0);
        for (int64_t i = 0; i < target_frames; ++i) {
            make_row(i, row.data());
            for (int64_t d = 0; d < width; ++d) {
                const double centered = row[static_cast<size_t>(d)] - sum[static_cast<size_t>(d)] / target_frames;
                squares[static_cast<size_t>(d)] += centered * centered;
            }
        }
        for (int64_t d = 0; d < width; ++d) {
            shift[static_cast<size_t>(d)] = static_cast<float>(sum[static_cast<size_t>(d)] / target_frames);
            const double std_dev = std::sqrt(squares[static_cast<size_t>(d)] / target_frames);
            scale[static_cast<size_t>(d)] = static_cast<float>(1.0 / std::max(std_dev, 1.0e-10));
        }
        normalized = true;
        ++op;
    }
    if (op >= chain.size() || chain[op].kind != ChainOp::Kind::Linear) {
        throw std::runtime_error("nyra forced aligner feature chain must be [cmvn,] linear, ...");
    }
    const auto & first = chain[op].linear;
    if (first.in_features != width) {
        throw std::runtime_error("nyra forced aligner feature chain expects " + std::to_string(first.in_features) +
                                 " input features, the backbone gives " + std::to_string(width));
    }
    int64_t dim = first.out_features;
    std::vector<float> out(static_cast<size_t>(target_frames * dim));
    parallel_ranges(target_frames, 64, threads, [&](int64_t begin, int64_t end) {
        std::vector<float> row(static_cast<size_t>(width));
        for (int64_t i = begin; i < end; ++i) {
            make_row(i, row.data());
            if (normalized) {
                for (int64_t d = 0; d < width; ++d) {
                    row[static_cast<size_t>(d)] =
                        (row[static_cast<size_t>(d)] - shift[static_cast<size_t>(d)]) * scale[static_cast<size_t>(d)];
                }
            }
            for (int64_t o = 0; o < dim; ++o) {
                const float * w = first.weight.data() + o * width;
                double acc = 0.0;
                for (int64_t d = 0; d < width; ++d) {
                    acc += static_cast<double>(w[d]) * row[static_cast<size_t>(d)];
                }
                out[static_cast<size_t>(i * dim + o)] = static_cast<float>(acc) + first.bias[static_cast<size_t>(o)];
            }
        }
    });
    ++op;

    for (; op < chain.size(); ++op) {
        const auto & step = chain[op];
        if (step.kind == ChainOp::Kind::Cmvn) {
            for (int64_t d = 0; d < dim; ++d) {
                double sum = 0.0;
                for (int64_t i = 0; i < target_frames; ++i) {
                    sum += out[static_cast<size_t>(i * dim + d)];
                }
                const double mean = sum / target_frames;
                double squares = 0.0;
                for (int64_t i = 0; i < target_frames; ++i) {
                    const double c = out[static_cast<size_t>(i * dim + d)] - mean;
                    squares += c * c;
                }
                const double std_dev = std::max(std::sqrt(squares / target_frames), 1.0e-10);
                for (int64_t i = 0; i < target_frames; ++i) {
                    auto & v = out[static_cast<size_t>(i * dim + d)];
                    v = static_cast<float>((v - mean) / std_dev);
                }
            }
        } else {
            const auto & linear = step.linear;
            if (linear.in_features != dim) {
                throw std::runtime_error("nyra forced aligner feature chain dimension mismatch");
            }
            std::vector<float> next(static_cast<size_t>(target_frames * linear.out_features));
            for (int64_t i = 0; i < target_frames; ++i) {
                for (int64_t o = 0; o < linear.out_features; ++o) {
                    double acc = 0.0;
                    for (int64_t d = 0; d < dim; ++d) {
                        acc += static_cast<double>(linear.weight[static_cast<size_t>(o * dim + d)]) *
                               out[static_cast<size_t>(i * dim + d)];
                    }
                    next[static_cast<size_t>(i * linear.out_features + o)] =
                        static_cast<float>(acc) + linear.bias[static_cast<size_t>(o)];
                }
            }
            out = std::move(next);
            dim = linear.out_features;
        }
    }
    if (dim != model.feature_dim) {
        throw std::runtime_error("nyra forced aligner feature chain produced an unexpected width");
    }
    return out;
}

BackboneFrontend::BackboneFrontend(
    std::shared_ptr<const NyraForcedAlignerAssets> assets,
    core::BackendConfig backend,
    assets::TensorStorageType weight_storage_type)
    : assets_(std::move(assets)),
      backend_(std::move(backend)),
      weight_storage_type_(weight_storage_type) {
    if (assets_ == nullptr || assets_->backbone_weights == nullptr) {
        throw std::runtime_error("nyra forced aligner frontend requires backbone weights");
    }
}

void BackboneFrontend::load_encoder() const {
    if (wav2vec2_ != nullptr || wavlm_ != nullptr) {
        return;
    }
    const auto & config = assets_->backbone_config;
    if (config.kind == BackboneKind::Wavlm) {
        auto wavlm_config = config.wavlm;
        wavlm_config.weight_storage_type = weight_storage_type_;
        wavlm_ = std::make_unique<modules::WavlmEncoderComponent>(
            modules::WavlmEncoderComponent::load_from_tensor_source(*assets_->backbone_weights, backend_, wavlm_config));
        return;
    }
    modules::Wav2Vec2EncoderWeightBinding binding;
    binding.conv_storage_type = weight_storage_type_;
    binding.positional_conv_storage_type = weight_storage_type_;
    binding.projection_storage_type = weight_storage_type_;
    binding.attention_storage_type = weight_storage_type_;
    binding.feed_forward_storage_type = weight_storage_type_;
    wav2vec2_ = std::make_unique<modules::Wav2Vec2EncoderRuntime>(
        modules::Wav2Vec2EncoderRuntime::load_from_tensor_source(
            assets_->backbone_weights,
            backend_,
            config.wav2vec2,
            binding));
}

BackboneFrames BackboneFrontend::compute(const std::vector<float> & mono_16k, const FrontendSpec & spec) const {
    BackboneFrames result;
    const int64_t n = static_cast<int64_t>(mono_16k.size());
    result.target_frames = 2 * backbone_frames(n);
    if (result.target_frames == 0) {
        return result;
    }
    const int64_t num_layers = assets_->backbone_config.num_hidden_layers;
    for (const int64_t layer : spec.layers) {
        if (layer < 0 || layer > num_layers) {
            throw std::runtime_error("nyra forced aligner needs backbone layer " + std::to_string(layer) +
                                     " but the backbone has " + std::to_string(num_layers));
        }
    }
    load_encoder();

    std::vector<float> padded(static_cast<size_t>(spec.lead_pad_samples + n), 0.0F);
    if (spec.dither != 0.0F) {
        const auto noise = torch_randn(n, static_cast<uint64_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            padded[static_cast<size_t>(spec.lead_pad_samples + i)] =
                mono_16k[static_cast<size_t>(i)] + spec.dither * noise[static_cast<size_t>(i)];
        }
    } else {
        std::copy(mono_16k.begin(), mono_16k.end(), padded.begin() + spec.lead_pad_samples);
    }

    const int64_t total = static_cast<int64_t>(padded.size());
    const auto starts = window_starts(total);
    const int64_t hidden = assets_->backbone_config.hidden_size;
    const int64_t width = hidden * static_cast<int64_t>(spec.layers.size());
    std::vector<int64_t> window_frames;
    window_frames.reserve(starts.size());
    for (const int64_t start : starts) {
        window_frames.push_back(backbone_frames(std::min(start + kWindowSamples, total) - start));
    }
    const auto ranges = stitch_ranges(starts, window_frames);
    const int64_t lead_frames = spec.lead_pad_samples / kHopSamples;
    int64_t stitched = 0;
    for (const auto & [begin, end] : ranges) {
        stitched += end - begin;
    }
    result.width = width;
    result.frames = std::max<int64_t>(0, stitched - lead_frames);
    result.values.resize(static_cast<size_t>(result.frames * width));
    if (spec.upsample_with_pad && lead_frames > 0) {
        result.lead_context.resize(static_cast<size_t>(width));
    }

    int64_t global = 0;
    for (size_t w = 0; w < starts.size(); ++w) {
        const int64_t start = starts[w];
        const int64_t end = std::min(start + kWindowSamples, total);
        std::vector<float> window(padded.begin() + start, padded.begin() + end);
        if (spec.wave_norm) {
            normalize_window(window);
        }
        const auto copy_window = [&](const auto & output) {
            if (output.tokens != window_frames[w] || output.hidden_size != hidden) {
                throw std::runtime_error("nyra forced aligner backbone returned " + std::to_string(output.tokens) +
                                         " frames for " + std::to_string(end - start) + " samples");
            }
            std::vector<const float *> layers;
            for (const int64_t index : spec.layers) {
                const auto found = std::find(output.layer_indices.begin(), output.layer_indices.end(), index);
                if (found == output.layer_indices.end()) {
                    throw std::runtime_error("nyra forced aligner backbone did not return layer " + std::to_string(index));
                }
                layers.push_back(output.hidden_states[static_cast<size_t>(found - output.layer_indices.begin())].data());
            }
            for (int64_t f = ranges[w].first; f < ranges[w].second; ++f, ++global) {
                float * row = nullptr;
                if (global >= lead_frames) {
                    row = result.values.data() + (global - lead_frames) * width;
                } else if (global == lead_frames - 1 && !result.lead_context.empty()) {
                    row = result.lead_context.data();
                } else {
                    continue;
                }
                for (size_t l = 0; l < layers.size(); ++l) {
                    std::copy(layers[l] + f * hidden, layers[l] + (f + 1) * hidden, row + static_cast<int64_t>(l) * hidden);
                }
            }
        };
        const int64_t samples = static_cast<int64_t>(window.size());
        if (wavlm_ != nullptr) {
            copy_window(wavlm_->encode_layers(window, 1, samples, spec.layers));
        } else {
            copy_window(wav2vec2_->encode_layers(window, 1, samples, spec.layers));
        }
    }
    debug::trace_log_scalar("nyra_forced_aligner.backbone_windows", static_cast<int64_t>(starts.size()));
    debug::trace_log_scalar("nyra_forced_aligner.backbone_frames", result.frames);
    return result;
}

}  // namespace engine::community_models::nyra_forced_aligner
