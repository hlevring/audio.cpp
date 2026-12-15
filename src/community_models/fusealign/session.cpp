#include "engine/community_models/fusealign/session.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::fusealign {

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char * kFamily = "fusealign";

std::shared_ptr<const FuseAlignAssets> require_assets(std::shared_ptr<const FuseAlignAssets> assets) {
    if (assets == nullptr || assets->weights == nullptr) {
        throw std::runtime_error("FuseAlign session requires loaded assets");
    }
    return assets;
}

std::shared_ptr<const engine::model_spec::ModelContract> require_contract(
    std::shared_ptr<const engine::model_spec::ModelContract> contract) {
    if (contract == nullptr) {
        throw std::runtime_error("FuseAlign session requires a model contract");
    }
    return contract;
}

runtime::SessionOptions normalize_session_options(
    runtime::SessionOptions options,
    const std::shared_ptr<const engine::model_spec::ModelContract> & contract) {
    runtime::validate_spec_backed_session_options(options, *require_contract(contract), kFamily, "FuseAlign");
    return options;
}

float parse_presence_threshold(const runtime::TaskRequest & request, float fallback) {
    const auto value = runtime::parse_finite_float_option(request.options, {"presence_threshold"});
    if (!value.has_value()) {
        return fallback;
    }
    if (*value < 0.0F || *value > 1.0F) {
        throw runtime::InvalidRequestError("FuseAlign presence_threshold must be between 0 and 1");
    }
    return *value;
}

std::vector<float> mono_16k(const runtime::AudioBuffer & audio) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty() ||
        audio.samples.size() % static_cast<size_t>(audio.channels) != 0) {
        throw runtime::InvalidRequestError("FuseAlign requires non-empty, valid audio input");
    }
    return engine::audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
        audio.samples, audio.sample_rate, audio.channels, kSampleRate, engine::audio::torchaudio_sinc_hann_float32_options());
}

}  // namespace

FuseAlignSession::FuseAlignSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const FuseAlignAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : RuntimeSessionBase(normalize_session_options(std::move(options), contract)),
      task_(std::move(task)),
      assets_(require_assets(std::move(assets))),
      contract_(require_contract(std::move(contract))) {
    if (task_.task != runtime::VoiceTaskKind::Alignment) {
        throw std::runtime_error("FuseAlign only supports VoiceTaskKind::Alignment");
    }
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("FuseAlign supports offline sessions only");
    }
    const auto matrix_type = runtime::parse_tensor_storage_option(
        RuntimeSessionBase::options().options,
        "fusealign.weight_type",
        assets::TensorStorageType::Native,
        {assets::TensorStorageType::Native, assets::TensorStorageType::F32, assets::TensorStorageType::F16});
    const auto load_start = Clock::now();
    runtime_ = std::make_unique<FuseAlignRuntime>(assets_, execution_context(), matrix_type);
    debug::timing_log_scalar("fusealign.weights_ms", debug::elapsed_ms(load_start, Clock::now()));
}

FuseAlignSession::~FuseAlignSession() = default;

std::string FuseAlignSession::family() const {
    return kFamily;
}

runtime::VoiceTaskKind FuseAlignSession::task_kind() const {
    return task_.task;
}

runtime::RunMode FuseAlignSession::run_mode() const {
    return task_.mode;
}

void FuseAlignSession::prepare(const runtime::SessionPreparationRequest & request) {
    if (!request.audio.has_value() || !request.text.has_value()) {
        throw std::runtime_error("FuseAlign prepare() requires audio and transcript contracts");
    }
    mark_prepared();
}

// FuseAlignAligner.align for one clip: every whitespace-separated token gets a span. Tokens with a letter or digit
// are aligned; the others are zero-width at the previous token's end. Words the model does not place (presence
// under the threshold) share the gap between their placed neighbours. Confidence is the presence probability.
runtime::TaskResult FuseAlignSession::run(const runtime::TaskRequest & request) {
    require_prepared("FuseAlign run()");
    if (!request.audio_input.has_value()) {
        throw runtime::InvalidRequestError("FuseAlign run() requires audio_input");
    }
    if (!request.text_input.has_value() || request.text_input->text.empty()) {
        throw runtime::InvalidRequestError("FuseAlign run() requires a transcript");
    }
    runtime::validate_spec_backed_request_options(request.options, *contract_, "FuseAlign");
    const auto wall_start = Clock::now();
    const auto & hp = assets_->hparams;
    const float threshold = parse_presence_threshold(request, hp.presence_threshold);
    const std::string & text = request.text_input->text;
    std::vector<std::string> tokens;
    try {
        check_utf8(text);
        tokens = split_whitespace(text);
    } catch (const std::invalid_argument & error) {
        throw runtime::InvalidRequestError(error.what());
    }

    const auto wav = mono_16k(*request.audio_input);
    std::vector<size_t> wordy;
    std::vector<std::string> wordy_tokens;
    for (size_t k = 0; k < tokens.size(); ++k) {
        if (is_wordy(tokens[k])) {
            wordy.push_back(k);
            wordy_tokens.push_back(tokens[k]);
        }
    }
    const double duration = static_cast<double>(wav.size()) / kSampleRate;
    FuseAlignPlacement placed;
    if (!wordy_tokens.empty()) {
        if (wav.size() < static_cast<size_t>(hp.patch_window)) {
            placed.intervals.assign(wordy_tokens.size(), std::nullopt);  // under one patch: nothing is placed
            placed.presence.assign(wordy_tokens.size(), 0.0F);
        } else {
            const size_t text_bytes = joined_text_bytes(wordy_tokens);
            if (static_cast<double>(wav.size()) > static_cast<double>(hp.max_seconds) * kSampleRate ||
                text_bytes > static_cast<size_t>(hp.max_text_bytes)) {
                throw runtime::InvalidRequestError(
                    "FuseAlign aligns one clip of at most " + std::to_string(hp.max_seconds) + " s with at most " +
                    std::to_string(hp.max_text_bytes) + " transcript bytes per request (got " +
                    std::to_string(duration) + " s, " + std::to_string(text_bytes) +
                    " bytes); split the audio and transcript into matching segments");
            }
            placed = runtime_->forward(wav, wordy_tokens, threshold);
        }
    }
    const std::vector<Interval> filled = fill_unplaced(placed.intervals, duration);

    const int64_t source_rate = request.audio_input->sample_rate;
    const int64_t source_samples =
        static_cast<int64_t>(request.audio_input->samples.size()) / request.audio_input->channels;
    const auto to_sample = [&](double seconds) {
        const auto sample = static_cast<int64_t>(std::llround(seconds * static_cast<double>(source_rate)));
        return std::clamp<int64_t>(sample, 0, source_samples);
    };
    runtime::TaskResult result;
    result.text_output = runtime::Transcript{text, request.text_input->language};
    result.word_timestamps.reserve(tokens.size());
    const double first_start = filled.empty() ? 0.0 : filled.front().first;
    std::optional<double> previous_end;
    size_t placed_words = 0;
    size_t j = 0;
    for (size_t k = 0; k < tokens.size(); ++k) {
        runtime::WordTimestamp timestamp;
        timestamp.word = tokens[k];
        if (j < wordy.size() && wordy[j] == k) {
            timestamp.span.start_sample = to_sample(filled[j].first);
            timestamp.span.end_sample = to_sample(filled[j].second);
            timestamp.confidence = placed.presence[j];
            placed_words += placed.intervals[j].has_value() ? 1 : 0;
            previous_end = filled[j].second;
            ++j;
        } else {
            const double t = previous_end.value_or(first_start);
            timestamp.span.start_sample = to_sample(t);
            timestamp.span.end_sample = timestamp.span.start_sample;
            previous_end = t;
        }
        result.word_timestamps.push_back(std::move(timestamp));
    }
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(wall_start, Clock::now()));
    debug::trace_log_scalar("fusealign.tokens", static_cast<int64_t>(tokens.size()));
    debug::trace_log_scalar("fusealign.placed_words", static_cast<int64_t>(placed_words));
    return result;
}

std::shared_ptr<runtime::IVoiceModelLoader> make_fusealign_loader() {
    runtime::SpecBackedVoiceModelConfig<FuseAlignAssets> config;
    config.family = kFamily;
    config.load_assets = load_fusealign_assets;
    config.create_session = [](const runtime::TaskSpec & task,
                               const runtime::SessionOptions & options,
                               std::shared_ptr<const FuseAlignAssets> assets,
                               std::shared_ptr<const engine::model_spec::ModelContract> contract) {
        return std::make_unique<FuseAlignSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::fusealign
