#include "engine/community_models/nyra_forced_aligner/session.h"

#include "engine/community_models/nyra_forced_aligner/alignment.h"
#include "engine/community_models/nyra_forced_aligner/text.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace engine::community_models::nyra_forced_aligner {

namespace {

using Clock = std::chrono::steady_clock;
using io::json::Value;

constexpr const char * kFamily = "nyra_forced_aligner";
constexpr const char * kSchema = "nyra_forced_aligner.alignment.v1";

std::shared_ptr<const NyraForcedAlignerAssets> require_assets(std::shared_ptr<const NyraForcedAlignerAssets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("nyra forced aligner session requires assets");
    }
    if (assets->backbone_weights == nullptr || assets->language_weights == nullptr) {
        throw std::runtime_error("nyra forced aligner tensor sources must not be null");
    }
    return assets;
}

std::shared_ptr<const engine::model_spec::ModelContract> require_contract(
    std::shared_ptr<const engine::model_spec::ModelContract> contract) {
    if (contract == nullptr) {
        throw std::runtime_error("nyra forced aligner session requires a model contract");
    }
    return contract;
}

runtime::SessionOptions normalize_session_options(
    runtime::SessionOptions options,
    const std::shared_ptr<const engine::model_spec::ModelContract> & contract) {
    runtime::validate_spec_backed_session_options(options, *require_contract(contract), kFamily, "nyra forced aligner");
    return options;
}

engine::assets::TensorStorageType parse_weight_storage_type(const runtime::SessionOptions & options) {
    return runtime::parse_tensor_storage_option(
        options.options,
        "nyra_forced_aligner.weight_type",
        engine::assets::TensorStorageType::Native,
        {engine::assets::TensorStorageType::Native,
         engine::assets::TensorStorageType::F32,
         engine::assets::TensorStorageType::F16});
}

double round3(double value) {
    return round_decimal(value, 3);
}

Value alignment_to_json(const Alignment & alignment, const std::string & language) {
    Value::Array words;
    words.reserve(alignment.words.size());
    for (const auto & word : alignment.words) {
        Value::Array phones;
        phones.reserve(word.phones.size());
        for (const auto & phone : word.phones) {
            phones.push_back(Value::make_object({
                {"phone", Value::make_string(phone.phone)},
                {"start", Value::make_number(round3(phone.start))},
                {"end", Value::make_number(round3(phone.end))},
            }));
        }
        words.push_back(Value::make_object({
            {"word", Value::make_string(word.word)},
            {"start", Value::make_number(round3(word.start))},
            {"end", Value::make_number(round3(word.end))},
            {"type", Value::make_string(word.type)},
            {"confidence", Value::make_number(round3(word.confidence))},
            {"estimated", Value::make_bool(word.estimated)},
            {"phones", Value::make_array(std::move(phones))},
        }));
    }
    Value::Array skipped;
    for (const auto & token : alignment.skipped) {
        skipped.push_back(Value::make_string(token));
    }
    return Value::make_object({
        {"language", Value::make_string(language)},
        {"duration", Value::make_number(round3(alignment.duration))},
        {"skipped_tokens", Value::make_array(std::move(skipped))},
        {"words", Value::make_array(std::move(words))},
    });
}

UnknownWords parse_unknown_words(const std::unordered_map<std::string, std::string> & options) {
    const auto it = options.find("unknown_words");
    if (it == options.end() || it->second.empty() || it->second == "estimate") {
        return UnknownWords::Estimate;
    }
    if (it->second == "skip") {
        return UnknownWords::Skip;
    }
    throw std::runtime_error("nyra forced aligner unknown_words must be estimate or skip, got '" + it->second + "'");
}

int64_t seconds_to_source_sample(double seconds, int64_t source_rate, int64_t source_samples) {
    const auto sample = static_cast<int64_t>(std::llround(seconds * static_cast<double>(source_rate)));
    return std::clamp<int64_t>(sample, 0, source_samples);
}

}  // namespace

NyraForcedAlignerSession::NyraForcedAlignerSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const NyraForcedAlignerAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : RuntimeSessionBase(normalize_session_options(std::move(options), contract)),
      task_(std::move(task)),
      assets_(require_assets(std::move(assets))),
      contract_(require_contract(std::move(contract))) {
    if (task_.task != runtime::VoiceTaskKind::Alignment) {
        throw std::runtime_error("nyra forced aligner only supports VoiceTaskKind::Alignment");
    }
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("nyra forced aligner currently supports offline sessions");
    }
    frontend_ = std::make_unique<BackboneFrontend>(
        assets_,
        RuntimeSessionBase::options().backend,
        parse_weight_storage_type(RuntimeSessionBase::options()));
}

std::string NyraForcedAlignerSession::family() const {
    return kFamily;
}

runtime::VoiceTaskKind NyraForcedAlignerSession::task_kind() const {
    return task_.task;
}

runtime::RunMode NyraForcedAlignerSession::run_mode() const {
    return task_.mode;
}

void NyraForcedAlignerSession::prepare(const runtime::SessionPreparationRequest & request) {
    if (!request.audio.has_value() || !request.text.has_value()) {
        throw std::runtime_error("nyra forced aligner prepare() requires audio and transcript contracts");
    }
    mark_prepared();
}

std::shared_ptr<const LanguageModel> NyraForcedAlignerSession::language_model(const std::string & language) {
    std::lock_guard<std::mutex> lock(languages_mutex_);
    if (const auto it = languages_.find(language); it != languages_.end()) {
        return it->second;
    }
    auto model = load_language_model(*assets_, language);
    languages_.emplace(language, model);
    return model;
}

runtime::TaskResult NyraForcedAlignerSession::run(const runtime::TaskRequest & request) {
    require_prepared("nyra forced aligner run()");
    if (!request.audio_input.has_value()) {
        throw std::runtime_error("nyra forced aligner run() requires audio_input");
    }
    if (!request.text_input.has_value() || request.text_input->text.empty()) {
        throw std::runtime_error("nyra forced aligner run() requires transcript text");
    }
    runtime::validate_spec_backed_request_options(request.options, *contract_, "nyra forced aligner");
    const auto wall_start = Clock::now();

    std::string language = request.text_input->language;
    if (const auto it = request.options.find("language"); it != request.options.end() && !it->second.empty()) {
        if (!language.empty() && normalize_language_code(language) != normalize_language_code(it->second)) {
            throw std::runtime_error(
                "nyra forced aligner request language '" + language + "' conflicts with option language '" +
                it->second + "'");
        }
        language = it->second;
    }
    if (language.empty()) {
        throw std::runtime_error("nyra forced aligner run() requires a transcript language");
    }
    language = normalize_language_code(language);
    bool boundary_correction = true;
    if (const auto it = request.options.find("boundary_correction"); it != request.options.end()) {
        boundary_correction = runtime::parse_bool_option(it->second, "boundary_correction");
    }

    const auto load_start = Clock::now();
    const auto model = language_model(language);
    const auto load_end = Clock::now();

    const auto text_start = Clock::now();
    PronunciationOverrides overrides;
    if (const auto it = request.options.find("pronunciations"); it != request.options.end() && !it->second.empty()) {
        overrides = parse_pronunciation_overrides(it->second, *model);
    }
    const auto tokenization =
        tokenize_transcript(*model, request.text_input->text, overrides, parse_unknown_words(request.options));
    const auto text_end = Clock::now();

    const auto & audio = *request.audio_input;
    if (audio.channels <= 0 || audio.sample_rate <= 0) {
        throw std::runtime_error("nyra forced aligner audio_input needs a positive sample rate and channel count");
    }
    const int64_t source_rate = audio.sample_rate;
    const int64_t source_samples = static_cast<int64_t>(audio.samples.size()) / audio.channels;
    const auto mono = audio.sample_rate == kSampleRate && audio.channels == 1
                          ? audio.samples
                          : engine::audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
                                audio.samples, audio.sample_rate, audio.channels, static_cast<int>(kSampleRate));
    if (static_cast<int64_t>(mono.size()) < kReceptiveField) {
        throw std::runtime_error("nyra forced aligner needs at least 25 ms of audio");
    }

    const auto frontend_start = Clock::now();
    const auto backbone = frontend_->compute(mono, model->frontend);
    const auto frontend_end = Clock::now();
    const auto projection_start = Clock::now();
    const int threads = std::max(1, RuntimeSessionBase::options().backend.threads);
    const auto features = project_features(backbone.values, backbone.frames, backbone.width, backbone.target_frames,
                                           *model, threads,
                                           backbone.lead_context.empty() ? nullptr : backbone.lead_context.data());
    const auto projection_end = Clock::now();

    Alignment alignment;
    alignment.duration = static_cast<double>(backbone.target_frames) * model->frame_shift;
    alignment.skipped = tokenization.skipped;
    double graph_ms = 0.0;
    double emission_ms = 0.0;
    double decode_ms = 0.0;
    double postprocess_ms = 0.0;
    int64_t graph_states = 0;
    double decoded_beam = 0.0;
    if (!tokenization.tokens.empty()) {
        const auto graph_start = Clock::now();
        const auto graph = build_decode_graph(tokenization.tokens, *model);
        const auto graph_end = Clock::now();
        const auto emission_costs =
            compute_emission_costs(*model, features, backbone.target_frames, graph.unique_pdfs, threads);
        const auto emission_end = Clock::now();
        std::vector<BeamAttempt> attempts;
        const auto path = decode_with_beam_ladder(graph, emission_costs, model->beam_ladder, &attempts);
        const auto decode_end = Clock::now();
        if (!path.has_value()) {
            throw std::runtime_error(
                "nyra forced aligner: alignment failed at all beams (" + std::to_string(tokenization.tokens.size()) +
                " tokens, " + std::to_string(backbone.target_frames) + " frames)");
        }
        const auto skipped = std::move(alignment.skipped);
        alignment = build_alignment(graph, *path, tokenization.tokens, *model, features, emission_costs);
        alignment.skipped = skipped;
        if (boundary_correction && model->boundary_correction.has_value()) {
            apply_boundary_correction(alignment, *model->boundary_correction);
        }
        const auto postprocess_end = Clock::now();
        graph_ms = engine::debug::elapsed_ms(graph_start, graph_end);
        emission_ms = engine::debug::elapsed_ms(graph_end, emission_end);
        decode_ms = engine::debug::elapsed_ms(emission_end, decode_end);
        postprocess_ms = engine::debug::elapsed_ms(decode_end, postprocess_end);
        graph_states = static_cast<int64_t>(graph.pdf.size());
        decoded_beam = attempts.empty() ? 0.0 : attempts.back().beam;
    }

    runtime::TaskResult result;
    result.text_output = runtime::Transcript{request.text_input->text, language};
    result.word_timestamps.reserve(alignment.words.size());
    for (const auto & word : alignment.words) {
        runtime::WordTimestamp timestamp;
        timestamp.span.start_sample = seconds_to_source_sample(word.start, source_rate, source_samples);
        timestamp.span.end_sample =
            std::max(timestamp.span.start_sample, seconds_to_source_sample(word.end, source_rate, source_samples));
        timestamp.word = word.word;
        timestamp.confidence = static_cast<float>(word.confidence);
        result.word_timestamps.push_back(std::move(timestamp));
    }
    result.custom_schema_output = runtime::CustomSchemaOutput{kSchema, alignment_to_json(alignment, language)};

    const auto wall_end = Clock::now();
    debug::timing_log_scalar("nyra_forced_aligner.language_load_ms", engine::debug::elapsed_ms(load_start, load_end));
    debug::timing_log_scalar("nyra_forced_aligner.text_ms", engine::debug::elapsed_ms(text_start, text_end));
    debug::timing_log_scalar("nyra_forced_aligner.backbone_ms", engine::debug::elapsed_ms(frontend_start, frontend_end));
    debug::timing_log_scalar(
        "nyra_forced_aligner.projection_ms", engine::debug::elapsed_ms(projection_start, projection_end));
    debug::timing_log_scalar("nyra_forced_aligner.graph_ms", graph_ms);
    debug::timing_log_scalar("nyra_forced_aligner.emission_ms", emission_ms);
    debug::timing_log_scalar("nyra_forced_aligner.decode_ms", decode_ms);
    debug::timing_log_scalar("nyra_forced_aligner.postprocess_ms", postprocess_ms);
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start, wall_end));
    debug::trace_log_scalar("nyra_forced_aligner.frames", backbone.target_frames);
    debug::trace_log_scalar("nyra_forced_aligner.tokens", static_cast<int64_t>(tokenization.tokens.size()));
    debug::trace_log_scalar(
        "nyra_forced_aligner.estimated_tokens",
        static_cast<int64_t>(std::count_if(tokenization.tokens.begin(), tokenization.tokens.end(), [](const Token & t) {
            return t.estimated;
        })));
    debug::trace_log_scalar("nyra_forced_aligner.skipped_tokens", static_cast<int64_t>(tokenization.skipped.size()));
    debug::trace_log_scalar("nyra_forced_aligner.graph_states", graph_states);
    debug::trace_log_scalar("nyra_forced_aligner.beam", decoded_beam);
    return result;
}

std::shared_ptr<runtime::IVoiceModelLoader> make_nyra_forced_aligner_loader() {
    runtime::SpecBackedVoiceModelConfig<NyraForcedAlignerAssets> config;
    config.family = kFamily;
    config.load_assets = load_nyra_forced_aligner_assets;
    config.create_session = [](const runtime::TaskSpec & task,
                               const runtime::SessionOptions & options,
                               std::shared_ptr<const NyraForcedAlignerAssets> assets,
                               std::shared_ptr<const engine::model_spec::ModelContract> contract) {
        return std::make_unique<NyraForcedAlignerSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::nyra_forced_aligner
