#include "engine/models/crisperwhisper/model.h"
#include "engine/community_models/fusealign/model.h"
#include "engine/community_models/nyra_forced_aligner/session.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/partial_text.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace engine::models::crisperwhisper {
namespace {

namespace nfa = engine::community_models::nyra_forced_aligner;
namespace fa = engine::community_models::fusealign;

constexpr const char * kWordTimingSchema = "crisperwhisper.word_timing.v1";
// timing_method=fusealign runs: at most this much attention time and these transcript bytes, below FuseAlign's
// 30 s / 1022-byte single-forward limits (plan_fusealign_segments).
constexpr double kFuseAlignSegmentSec = 25.0;
constexpr size_t kFuseAlignSegmentBytes = 1000;

std::string aligned_kind(const std::string & type) {
    if (type == "w") return "word";
    if (type == "f") return "filler";
    if (type == "s") return "sound";
    if (type == "c") return "cutoff";
    return type;
}

double round_ms(double seconds) {
    return std::round(seconds * 1000.0) / 1000.0;
}

class CrisperWhisperSession final : public runtime::RuntimeSessionBase,
    public runtime::IOfflineVoiceTaskSession, public runtime::IStreamingVoiceTaskSession {
public:
    CrisperWhisperSession(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const CrisperWhisperAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), assets_(std::move(assets)), contract_(std::move(contract)),
          mode_(task.mode), task_(task.task) {
        runtime::validate_spec_backed_session_options(options, *contract_, "crisperwhisper", "CrisperWhisper");
        if (task_ != runtime::VoiceTaskKind::Asr && task_ != runtime::VoiceTaskKind::Alignment) {
            throw std::runtime_error("CrisperWhisper requires an ASR or alignment session");
        }
        if (task_ == runtime::VoiceTaskKind::Alignment && mode_ != runtime::RunMode::Offline) {
            throw std::runtime_error("CrisperWhisper alignment requires offline mode");
        }
        weight_type_ = assets::parse_tensor_storage_type(
            runtime::find_option(options.options, {"crisperwhisper.weight_type"}).value_or("native"));
        attention_ = core::parse_attention_preference(
            runtime::find_option(options.options, {"crisperwhisper.attention"}).value_or("auto"),
            "crisperwhisper.attention");
        mem_saver_ = runtime::parse_bool_option(
            runtime::find_option(options.options, {"crisperwhisper.mem_saver"}).value_or("false"),
            "crisperwhisper.mem_saver");
        if (!mem_saver_) {
            load_asr();
        }
        if (const auto aligner_path = runtime::find_option(options.options, {"crisperwhisper.forced_aligner_path"})) {
            aligner_options_.backend = options.backend;
            for (const auto & [key, value] : options.options) {
                if (key.rfind("nyra_forced_aligner.", 0) == 0) {
                    aligner_options_.options.emplace(key, value);
                }
            }
            aligner_assets_ = nfa::load_nyra_forced_aligner_assets(*aligner_path);
            if (!mem_saver_) {
                load_aligner();
            }
        }
        if (const auto fusealign_path = runtime::find_option(options.options, {"crisperwhisper.fusealign_path"})) {
            fusealign_weight_type_ = runtime::parse_tensor_storage_option(options.options, "fusealign.weight_type",
                assets::TensorStorageType::Native,
                {assets::TensorStorageType::Native, assets::TensorStorageType::F32, assets::TensorStorageType::F16});
            fusealign_assets_ = fa::load_fusealign_assets(*fusealign_path);
            if (!mem_saver_) {
                load_fusealign();
            }
        }
    }
    std::string family() const override { return "crisperwhisper"; }
    runtime::VoiceTaskKind task_kind() const override { return task_; }
    runtime::RunMode run_mode() const override { return mode_; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "CrisperWhisper");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("CrisperWhisper run");
        begin(request);
        while (next_chunk_ < chunks_.size()) {
            decode_chunk();
        }
        return finalize();
    }
    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::None;
        policy.output = runtime::StreamingOutputKind::PullEvents;
        return policy;
    }
    void start_stream(const runtime::TaskRequest & request) override {
        require_prepared("CrisperWhisper start_stream");
        begin(request);
    }
    std::optional<runtime::StreamEvent> next_stream_event() override {
        if (!started_) {
            throw std::runtime_error("CrisperWhisper stream has not started");
        }
        if (next_chunk_ == chunks_.size()) {
            return std::nullopt;
        }
        decode_chunk();
        runtime::StreamEvent event;
        auto delta = publisher_.publish(result_.text_output->text);
        if (!delta.empty()) {
            event.partial_text = runtime::Transcript{std::move(delta), language_};
        }
        event.word_timestamps = result_.word_timestamps;
        return event;
    }
    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk &) override {
        throw std::runtime_error("CrisperWhisper streaming requires complete audio; output is committed per continuation window");
    }
    runtime::TaskResult finalize() override {
        if (!started_ || next_chunk_ != chunks_.size()) {
            throw std::runtime_error("CrisperWhisper finalize requires all continuation windows to finish");
        }
        release_asr();
        if (task_ == runtime::VoiceTaskKind::Alignment) {
            std::vector<CrisperWhisperWord> hypothesis;
            for (const auto & word : result_.word_timestamps) {
                hypothesis.push_back({word.word, static_cast<double>(word.span.start_sample) / sample_rate_,
                    static_cast<double>(word.span.end_sample) / sample_rate_});
            }
            const auto aligned = align_transcript(transcript_, hypothesis, static_cast<double>(audio_.size()) / 16000);
            result_.word_timestamps.clear();
            result_.text_output->text.clear();
            for (const auto & word : aligned) {
                runtime::WordTimestamp timed;
                timed.word = word.text;
                timed.span = {std::llround(word.start * sample_rate_), std::llround(word.end * sample_rate_)};
                result_.word_timestamps.push_back(std::move(timed));
                if (!result_.text_output->text.empty()) {
                    result_.text_output->text += ' ';
                }
                result_.text_output->text += word.text;
            }
            if (forced_timing_) {
                apply_forced_alignment(aligned);
            } else if (fusealign_timing_) {
                apply_fusealign_alignment(aligned);
            }
        } else if (forced_timing_) {
            apply_forced_alignment(committed_);
        } else if (fusealign_timing_) {
            apply_fusealign_alignment(committed_);
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start_time_));
        auto result = std::move(result_);
        reset();
        return result;
    }
    void reset() override {
        started_ = false;
        next_chunk_ = 0;
        audio_.clear();
        chunks_.clear();
        words_.clear();
        committed_.clear();
        publisher_.reset();
        result_ = {};
    }

private:
    void begin(const runtime::TaskRequest & request) {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "CrisperWhisper");
        if (!request.audio_input) {
            throw std::runtime_error("CrisperWhisper requires audio input");
        }
        reset();
        start_time_ = std::chrono::steady_clock::now();
        language_ = runtime::find_option(request.options, {"language"}).value_or("en");
        transcription_mode_ = runtime::find_option(request.options, {"transcription_mode"}).value_or("verbatim");
        transcript_ = request.text_input ? io::trim_ascii_whitespace(request.text_input->text) : "";
        if ((transcription_mode_ == "verbatimize" || task_ == runtime::VoiceTaskKind::Alignment) && transcript_.empty()) {
            throw std::runtime_error("CrisperWhisper alignment and verbatimize require transcript text input");
        }
        if (task_ == runtime::VoiceTaskKind::Alignment && transcription_mode_ == "verbatimize") {
            throw std::runtime_error("CrisperWhisper alignment requires transcription_mode=verbatim or intended");
        }
        max_tokens_ = runtime::parse_i64_option(request.options, {"max_tokens"}).value_or(256);
        return_timestamps_ = runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        const auto timing_method = runtime::find_option(request.options, {"timing_method"}).value_or("attention");
        forced_timing_ = timing_method == "forced_aligner";
        fusealign_timing_ = timing_method == "fusealign";
        if (forced_timing_ && aligner_assets_ == nullptr) {
            throw std::runtime_error("CrisperWhisper timing_method=forced_aligner requires --session-option "
                "crisperwhisper.forced_aligner_path=<nyra forced aligner package>");
        }
        if (fusealign_timing_ && fusealign_assets_ == nullptr) {
            throw std::runtime_error("CrisperWhisper timing_method=fusealign requires --session-option "
                "crisperwhisper.fusealign_path=<FuseAlign GGUF>");
        }
        aligner_segment_sec_ = runtime::parse_float_option(request.options, {"forced_aligner_segment_sec"}).value_or(60.0f);
        if (!std::isfinite(aligner_segment_sec_) || aligner_segment_sec_ < 0 ||
            (aligner_segment_sec_ > 0 && aligner_segment_sec_ < 5)) {
            throw std::runtime_error("CrisperWhisper forced_aligner_segment_sec must be 0 (whole input) or at least 5");
        }
        return_timestamps_ = return_timestamps_ || forced_timing_ || fusealign_timing_ ||
            task_ == runtime::VoiceTaskKind::Alignment;
        const auto & audio = *request.audio_input;
        sample_rate_ = audio.sample_rate;
        audio_ = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio.samples, audio.sample_rate, audio.channels, audio.sample_rate);
        if (sample_rate_ != 16000) {
            audio_ = audio::resample_mono_soxr_or_sinc(audio_, sample_rate_, 16000, {});
        }
        if (transcription_mode_ == "verbatimize" && audio_.size() > 480000) {
            throw std::runtime_error("CrisperWhisper verbatimize requires audio no longer than 30 seconds");
        }
        // auto_overlap is the auto plan with each window reaching back audio_chunk_overlap_sec (see plan_seek_window).
        // CrisperWhisper only: a plain Whisper checkpoint transcribes each window from its start, so it would repeat
        // the overlap; it keeps the auto plan.
        const auto requested_mode = runtime::find_option(request.options, {"audio_chunk_mode"});
        const bool auto_overlap = requested_mode.has_value() && *requested_mode == "auto_overlap";
        const bool plain = !assets_->tokenizer->find_token_id("[verbatim_1]");
        reach_back_ = auto_overlap && !plain;
        if (auto_overlap && plain) {
            trace(debug::LogLevel::Info, "crisperwhisper", "audio_chunk_mode=auto_overlap needs a CrisperWhisper "
                "checkpoint; this plain Whisper checkpoint uses auto");
        }
        const auto chunk_mode = transcription_mode_ == "verbatimize" ? audio::AudioChunkMode::None :
            auto_overlap ? audio::AudioChunkMode::Auto : audio::parse_audio_chunk_mode(request.options);
        const float duration = chunk_mode == audio::AudioChunkMode::None ? 30.0f :
            audio::parse_audio_chunk_seconds_override(request.options).value_or(30.0f);
        const float overlap = chunk_mode == audio::AudioChunkMode::None ? 0.0f :
            runtime::parse_float_option(request.options, {"audio_chunk_overlap_sec"}).value_or(4.0f);
        if (!std::isfinite(duration) || duration <= 0 || duration > 30 ||
            !std::isfinite(overlap) || overlap < 0 || overlap >= duration) {
            throw std::runtime_error("CrisperWhisper requires 0 <= audio_chunk_overlap_sec < audio_chunk_duration_sec <= 30");
        }
        if (chunk_mode != audio::AudioChunkMode::Auto && chunk_mode != audio::AudioChunkMode::Fixed &&
            chunk_mode != audio::AudioChunkMode::None) {
            throw std::runtime_error("CrisperWhisper continuation supports auto, auto_overlap, fixed or none audio chunking");
        }
        if (chunk_mode == audio::AudioChunkMode::None && audio_.size() > 480000) {
            throw std::runtime_error("CrisperWhisper audio exceeds 30 seconds; use audio_chunk_mode=auto");
        }
        hop_ = static_cast<int64_t>((duration - overlap) * 16000);
        window_ = static_cast<int64_t>(duration * 16000);
        // auto: each window starts where the previous one's last kept word ends (openai/whisper seek with word
        // timestamps), so a window that stops early does not drop the rest of its audio. auto_overlap: the same,
        // audio_chunk_overlap_sec earlier. fixed: constant hop.
        seek_ = chunk_mode == audio::AudioChunkMode::Auto && static_cast<int64_t>(audio_.size()) > window_;
        if (seek_) {
            chunks_ = {make_span(0)};
        } else {
            chunks_ = audio::plan_audio_chunks(audio_.size(), {window_, hop_});
            // The shared planner emits every hop; continuation stops at the first
            // window that already covers the input end, as the reference does.
            const auto last = std::find_if(chunks_.begin(), chunks_.end(), [&](const auto & span) {
                return span.copy_start_sample + span.valid_samples >= static_cast<int64_t>(audio_.size());
            });
            if (last != chunks_.end()) {
                chunks_.erase(last + 1, chunks_.end());
            }
        }
        single_window_ = !seek_ && chunks_.size() == 1;
        result_.text_output = runtime::Transcript{"", language_};
        load_asr();
        started_ = true;
        trace(debug::LogLevel::Info, "crisperwhisper", "language=" + language_ + " mode=" + transcription_mode_ +
            " windows=" + (seek_ ? std::string("seek") : std::to_string(chunks_.size())) +
            " max_tokens=" + std::to_string(max_tokens_));
    }
    void load_asr() {
        if (runtime_ != nullptr) {
            return;
        }
        const auto load_start = std::chrono::steady_clock::now();
        weights_ = load_weights(*assets_, execution_context(), weight_type_);
        runtime_ = std::make_unique<CrisperWhisperEncoderDecoderRuntime>(*assets_, *weights_, execution_context(),
            attention_);
        debug::timing_log_scalar("crisperwhisper.load_ms", debug::elapsed_ms(load_start));
    }
    // mem_saver: CrisperWhisper's weights and graphs go before the forced aligner loads, so the peak is the larger
    // of the two models rather than their sum. The next request loads them again.
    void release_asr() {
        if (mem_saver_) {
            runtime_.reset();
            weights_.reset();
        }
    }
    void load_aligner() {
        if (aligner_ == nullptr) {
            aligner_ = std::make_unique<nfa::NyraForcedAlignerSession>(
                runtime::TaskSpec{runtime::VoiceTaskKind::Alignment, runtime::RunMode::Offline},
                aligner_options_, aligner_assets_, runtime::require_model_contract("nyra_forced_aligner"));
        }
    }
    // FuseAlign runs on the session's own backend and execution context.
    void load_fusealign() {
        if (fusealign_ == nullptr) {
            const auto load_start = std::chrono::steady_clock::now();
            fusealign_ = std::make_unique<fa::FuseAlignRuntime>(fusealign_assets_, execution_context(),
                fusealign_weight_type_);
            debug::timing_log_scalar("crisperwhisper.fusealign_load_ms", debug::elapsed_ms(load_start));
        }
    }
    void decode_chunk() {
        const auto span = chunks_.at(next_chunk_);
        std::string context;
        for (size_t i = words_.size() > 12 ? words_.size() - 12 : 0; i < words_.size(); ++i) {
            if (!context.empty()) {
                context += ' ';
            }
            context += words_[i];
        }
        const std::vector<float> samples(audio_.begin() + span.copy_start_sample,
            audio_.begin() + span.copy_start_sample + span.valid_samples);
        const bool final_window = span.copy_start_sample + span.valid_samples >= static_cast<int64_t>(audio_.size());
        const auto decoded = runtime_->transcribe(samples,
            assets_->prompt(language_, transcription_mode_, context, transcript_), max_tokens_, language_,
            single_window_ ? 0.0 : (seek_ ? final_window : next_chunk_ + 1 == chunks_.size()) ? 2.0 : 4.0,
            transcription_mode_ == "verbatimize" ? std::vector<int32_t>{} :
                assets_->prompt(language_, transcription_mode_ == "verbatim" ? "intended" : "verbatim", context));
        const auto & words = decoded.words;
        size_t keep = words.size();
        std::optional<int64_t> next_start;
        if (seek_) {
            const auto speech = speech_frames(decoded.features);
            CrisperWhisperSeekWindow window;
            window.start = span.copy_start_sample;
            window.samples = span.valid_samples;
            window.input_samples = static_cast<int64_t>(audio_.size());
            window.window_samples = window_;
            window.overlap_samples = window_ - hop_;
            window.reach_back = reach_back_;
            window.reached_eos = decoded.reached_eos;
            window.words = &words;
            window.speech = &speech;
            const auto plan = plan_seek_window(window);
            keep = plan.keep;
            next_start = plan.next_start;
        } else if (next_chunk_ + 1 < chunks_.size()) {
            const auto overlap = std::find_if(words.begin(), words.end(), [&](const auto & word) {
                return word.start >= static_cast<double>(hop_) / 16000;
            });
            const bool placed = std::any_of(words.begin(), words.end(), [](const auto & word) { return word.start >= 0; });
            const size_t count_drop = words.size() > 2 ? words.size() - 2 : 0;
            // CrisperWhisper skips the audio its <ctx> prompt already covers, so it may commit up to the last two words.
            // A plain Whisper checkpoint transcribes the next window from its start: commit only the words before it.
            const bool plain = !assets_->tokenizer->find_token_id("[verbatim_1]");
            const auto before_next = static_cast<size_t>(overlap - words.begin());
            keep = placed ? (plain ? before_next : std::max(count_drop, before_next)) : count_drop;
        }
        const double offset = static_cast<double>(span.copy_start_sample) / 16000;
        for (size_t i = 0; i < keep; ++i) {
            const auto & word = words[i];
            words_.push_back(word.text);
            if (!result_.text_output->text.empty()) {
                result_.text_output->text += ' ';
            }
            result_.text_output->text += word.text;
            if ((forced_timing_ || fusealign_timing_) && task_ == runtime::VoiceTaskKind::Asr) {
                committed_.push_back(word.start >= 0 ? CrisperWhisperWord{word.text, word.start + offset, word.end + offset}
                                                     : CrisperWhisperWord{word.text});
            }
            if (return_timestamps_ && word.start >= 0) {
                runtime::WordTimestamp timed;
                timed.word = word.text;
                timed.span = {std::llround((word.start + offset) * sample_rate_),
                              std::llround((word.end + offset) * sample_rate_)};
                if (!result_.word_timestamps.empty()) {
                    timed.span.start_sample = std::max(timed.span.start_sample, result_.word_timestamps.back().span.end_sample);
                    timed.span.end_sample = std::max(timed.span.end_sample, timed.span.start_sample);
                }
                result_.word_timestamps.push_back(std::move(timed));
            }
        }
        if (single_window_) {
            result_.text_output->text = io::trim_ascii_whitespace(assets_->decode_text(decoded.tokens));
        }
        trace(debug::LogLevel::Info, "crisperwhisper", "window=" + std::to_string(next_chunk_) +
            " tokens=" + std::to_string(decoded.tokens.size()) + " committed_words=" + std::to_string(keep) +
            " eos=" + (decoded.reached_eos ? "true" : "false") +
            (seek_ ? " start_sec=" + seconds(span.copy_start_sample) +
                " next_sec=" + (next_start ? seconds(*next_start) : std::string("end")) : std::string()));
        if (next_start) {
            chunks_.push_back(make_span(*next_start));
        }
        ++next_chunk_;
    }
    // `words` re-timed by the aligner on the input slice [start, end), in input seconds. Throws when the alignment
    // fails or its pieces do not follow the words.
    std::vector<CrisperWhisperTimedWord> align_segment(const std::vector<CrisperWhisperWord> & words,
        const std::string & text, const std::string & language, double start, double end) {
        const auto first = std::clamp<int64_t>(std::llround(start * 16000), 0, static_cast<int64_t>(audio_.size()));
        const auto last = std::clamp<int64_t>(std::llround(end * 16000), first, static_cast<int64_t>(audio_.size()));
        runtime::TaskRequest request;
        request.audio_input = runtime::AudioBuffer{};
        request.audio_input->samples.assign(audio_.begin() + first, audio_.begin() + last);
        request.audio_input->sample_rate = 16000;
        request.audio_input->channels = 1;
        request.text_input = runtime::Transcript{text, language};
        aligner_->prepare(runtime::build_preparation_request(request));
        const auto aligned = aligner_->run(request);
        const auto & items = aligned.custom_schema_output->data.require("words").as_array();
        if (items.size() != aligned.word_timestamps.size()) {
            throw std::runtime_error("forced aligner word lists disagree");
        }
        const double offset = static_cast<double>(first) / 16000;
        std::vector<CrisperWhisperAlignedPiece> pieces(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            auto & piece = pieces[i];
            piece.text = aligned.word_timestamps[i].word;
            piece.start = items[i].require("start").as_number() + offset;
            piece.end = items[i].require("end").as_number() + offset;
            piece.confidence = aligned.word_timestamps[i].confidence;
            piece.estimated = items[i].require("estimated").as_bool();
            piece.kind = aligned_kind(items[i].require("type").as_string());
            for (const auto & phone : items[i].require("phones").as_array()) {
                piece.phones.push_back({phone.require("phone").as_string(),
                    phone.require("start").as_number() + offset, phone.require("end").as_number() + offset});
            }
        }
        return retime_words(words, pieces, language == "ja");
    }
    // Re-times `words` with the nyra forced aligner, like CrisperWhisper's timing_method="forced_aligner", in
    // segments of about forced_aligner_segment_sec (plan_alignment_segments). A language the aligner package lacks
    // keeps the attention timings, and a segment that fails keeps them for its own words; the word_timing output
    // reports timing_method attention when no segment was aligned.
    void apply_forced_alignment(const std::vector<CrisperWhisperWord> & words) {
        const auto align_start = std::chrono::steady_clock::now();
        const auto language = nfa::normalize_language_code(language_);
        std::string method = "attention";
        auto timed = retime_words(words, {});
        const auto segments = plan_alignment_segments(words, static_cast<double>(audio_.size()) / 16000,
            aligner_segment_sec_);
        size_t aligned_segments = 0, failed_segments = 0;
        if (aligner_assets_->languages.count(language) == 0) {
            trace(debug::LogLevel::Warning, "crisperwhisper", "the forced aligner package has no language " +
                language + "; keeping attention word timings");
        } else {
            load_aligner();
            std::vector<std::optional<std::vector<CrisperWhisperTimedWord>>> aligned(segments.size());
            for (size_t i = 0; i < segments.size(); ++i) {
                const auto & segment = segments[i];
                const auto run_begin = words.begin() + static_cast<std::ptrdiff_t>(segment.context_first);
                const std::vector<CrisperWhisperWord> run(run_begin,
                    run_begin + static_cast<std::ptrdiff_t>(segment.context_count));
                std::string text;
                for (const auto & word : run) {
                    text += (text.empty() ? "" : " ") + word.text;
                }
                if (io::trim_ascii_whitespace(text).empty()) {
                    continue;
                }
                try {
                    aligned[i] = align_segment(run, text, language, segment.start, segment.end);
                    ++aligned_segments;
                } catch (const std::runtime_error & error) {
                    ++failed_segments;
                    std::ostringstream where;
                    where << std::fixed << std::setprecision(2) << segment.start << "-" << segment.end << " s";
                    trace(debug::LogLevel::Warning, "crisperwhisper", "forced alignment failed at " + where.str() +
                        " (" + error.what() + "); keeping attention timings for its " +
                        std::to_string(segment.count) + " words");
                }
            }
            if (mem_saver_) {
                aligner_.reset();
            }
            if (aligned_segments > 0) {
                timed = merge_aligned_segments(words, segments, aligned);
                method = "forced_aligner";
            }
        }
        trace(debug::LogLevel::Info, "crisperwhisper", "forced alignment segments=" + std::to_string(segments.size()) +
            " aligned=" + std::to_string(aligned_segments) + " failed=" + std::to_string(failed_segments));
        publish_word_timing(timed, method, "forced_aligner", language, segments.size(), failed_segments, true);
        debug::timing_log_scalar("crisperwhisper.forced_alignment_ms", debug::elapsed_ms(align_start));
    }
    // Re-times `words` with FuseAlign (timing_method=fusealign) in non-overlapping runs of at most
    // kFuseAlignSegmentSec of attention time and kFuseAlignSegmentBytes of tokens (plan_fusealign_segments). A run
    // that fails keeps attention timings for its words; FuseAlign needs no language.
    void apply_fusealign_alignment(const std::vector<CrisperWhisperWord> & words) {
        const auto align_start = std::chrono::steady_clock::now();
        const double duration = static_cast<double>(audio_.size()) / 16000;
        std::vector<std::optional<std::string>> tokens;
        tokens.reserve(words.size());
        for (const auto & word : words) {
            tokens.push_back(fusealign_token(word.text));
        }
        const auto segments = plan_fusealign_segments(words, tokens, duration, kFuseAlignSegmentSec,
            kFuseAlignSegmentBytes);
        load_fusealign();
        std::vector<std::optional<std::vector<CrisperWhisperTimedWord>>> aligned(segments.size());
        size_t aligned_segments = 0, failed_segments = 0;
        for (size_t i = 0; i < segments.size(); ++i) {
            try {
                aligned[i] = fusealign_segment(words, tokens, segments[i]);
                ++aligned_segments;
            } catch (const std::exception & error) {
                ++failed_segments;
                std::ostringstream where;
                where << std::fixed << std::setprecision(2) << segments[i].start << "-" << segments[i].end << " s";
                trace(debug::LogLevel::Warning, "crisperwhisper", "FuseAlign failed at " + where.str() + " (" +
                    error.what() + "); keeping attention timings for its " + std::to_string(segments[i].count) +
                    " words");
            }
        }
        if (mem_saver_) {
            fusealign_.reset();
        }
        std::string method = "attention";
        auto timed = retime_words(words, {});
        if (aligned_segments > 0) {
            timed = merge_aligned_segments(words, segments, aligned);
            finish_fusealign_timing(timed, duration);
            method = "fusealign";
        }
        trace(debug::LogLevel::Info, "crisperwhisper", "FuseAlign segments=" + std::to_string(segments.size()) +
            " aligned=" + std::to_string(aligned_segments) + " failed=" + std::to_string(failed_segments));
        publish_word_timing(timed, method, "fusealign", language_, segments.size(), failed_segments, false);
        debug::timing_log_scalar("crisperwhisper.fusealign_ms", debug::elapsed_ms(align_start));
    }
    // One FuseAlign run: its words with a token, split on whitespace, aligned on the run's slice. A word the model
    // places gets the span of its placed pieces and their lowest presence as confidence; the others keep their
    // attention timing (merge_aligned_segments clamps them between their aligned neighbours).
    std::vector<CrisperWhisperTimedWord> fusealign_segment(const std::vector<CrisperWhisperWord> & words,
        const std::vector<std::optional<std::string>> & tokens, const CrisperWhisperAlignmentSegment & segment) {
        std::vector<CrisperWhisperTimedWord> out(segment.count);
        std::vector<std::string> pieces;
        std::vector<size_t> owner;
        for (size_t k = 0; k < segment.count; ++k) {
            const auto & word = words[segment.first + k];
            out[k].text = word.text;
            out[k].start = word.start;
            out[k].end = word.start < 0 ? word.start : word.end;
            if (!tokens[segment.first + k]) {
                continue;
            }
            for (auto & piece : fa::split_whitespace(*tokens[segment.first + k])) {
                if (fa::is_wordy(piece)) {
                    pieces.push_back(std::move(piece));
                    owner.push_back(k);
                }
            }
        }
        const auto & hp = fusealign_assets_->hparams;
        // Slice edges round down to a sample, as the validated pipeline (align_alt.py) cut them.
        const auto first = std::clamp<int64_t>(static_cast<int64_t>(std::floor(segment.start * 16000)), 0,
            static_cast<int64_t>(audio_.size()));
        const auto last = std::clamp<int64_t>(static_cast<int64_t>(std::floor(segment.end * 16000)), first,
            static_cast<int64_t>(audio_.size()));
        if (pieces.empty() || last - first < hp.patch_window) {
            return out;  // nothing to align, or under one audio patch: attention timings
        }
        if (static_cast<double>(last - first) > static_cast<double>(hp.max_seconds) * 16000 ||
            fa::joined_text_bytes(pieces) > static_cast<size_t>(hp.max_text_bytes)) {
            throw std::runtime_error("the run exceeds FuseAlign's single-forward limits");
        }
        const std::vector<float> slice(audio_.begin() + first, audio_.begin() + last);
        const auto placed = fusealign_->forward(slice, pieces, hp.presence_threshold);
        const double offset = static_cast<double>(first) / 16000;
        for (size_t j = 0; j < pieces.size(); ++j) {
            if (!placed.intervals[j]) {
                continue;
            }
            auto & word = out[owner[j]];
            const double start = placed.intervals[j]->first + offset;
            const double end = placed.intervals[j]->second + offset;
            if (!word.forced) {
                word.forced = true;
                word.start = start;
                word.end = end;
                word.confidence = placed.presence[j];
            } else {
                word.end = std::max(word.end, end);
                word.confidence = std::min(word.confidence, placed.presence[j]);
            }
        }
        return out;
    }
    // Replaces the result's word timestamps with `timed` and adds the crisperwhisper.word_timing.v1 output. Words
    // timed by the aligner carry timing_source `source` and their confidence; nyra adds estimated, kind and phones.
    void publish_word_timing(const std::vector<CrisperWhisperTimedWord> & timed, const std::string & method,
        const std::string & source, const std::string & language, size_t segments, size_t failed_segments,
        bool nyra_details) {
        result_.word_timestamps.clear();
        io::json::Value::Array items;
        for (const auto & word : timed) {
            runtime::WordTimestamp out;
            out.word = word.text;
            out.span = {std::llround(word.start * sample_rate_), std::llround(word.end * sample_rate_)};
            out.confidence = word.confidence;
            result_.word_timestamps.push_back(std::move(out));
            io::json::Value::Object item{
                {"word", io::json::Value::make_string(word.text)},
                {"start", io::json::Value::make_number(round_ms(word.start))},
                {"end", io::json::Value::make_number(round_ms(word.end))},
                {"timing_source", io::json::Value::make_string(word.forced ? source : "attention")},
            };
            if (word.forced && !nyra_details) {
                item.emplace("confidence", io::json::Value::make_number(round_ms(word.confidence)));
            } else if (word.forced) {
                io::json::Value::Array phones;
                for (const auto & phone : word.phones) {
                    phones.push_back(io::json::Value::make_object({
                        {"phone", io::json::Value::make_string(phone.phone)},
                        {"start", io::json::Value::make_number(round_ms(phone.start))},
                        {"end", io::json::Value::make_number(round_ms(phone.end))},
                    }));
                }
                item.emplace("confidence", io::json::Value::make_number(round_ms(word.confidence)));
                item.emplace("estimated", io::json::Value::make_bool(word.estimated));
                item.emplace("kind", io::json::Value::make_string(word.kind));
                item.emplace("phones", io::json::Value::make_array(std::move(phones)));
            }
            items.push_back(io::json::Value::make_object(std::move(item)));
        }
        result_.custom_schema_output = runtime::CustomSchemaOutput{kWordTimingSchema, io::json::Value::make_object({
            {"timing_method", io::json::Value::make_string(method)},
            {"language", io::json::Value::make_string(language)},
            {"alignment_segments", io::json::Value::make_number(static_cast<double>(segments))},
            {"failed_alignment_segments", io::json::Value::make_number(static_cast<double>(failed_segments))},
            {"words", io::json::Value::make_array(std::move(items))},
        })};
    }
    audio::AudioChunkSpan make_span(int64_t start) const {
        audio::AudioChunkSpan span;
        span.index = static_cast<int64_t>(chunks_.size());
        span.output_start_sample = span.copy_start_sample = start;
        span.valid_samples = std::min<int64_t>(window_, static_cast<int64_t>(audio_.size()) - start);
        return span;
    }
    static std::string seconds(int64_t samples) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(2) << static_cast<double>(samples) / 16000;
        return out.str();
    }
    std::shared_ptr<const CrisperWhisperAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<CrisperWhisperWeights> weights_;
    std::unique_ptr<CrisperWhisperEncoderDecoderRuntime> runtime_;
    std::shared_ptr<const nfa::NyraForcedAlignerAssets> aligner_assets_;
    runtime::SessionOptions aligner_options_;
    std::unique_ptr<nfa::NyraForcedAlignerSession> aligner_;
    std::shared_ptr<const fa::FuseAlignAssets> fusealign_assets_;
    std::unique_ptr<fa::FuseAlignRuntime> fusealign_;
    assets::TensorStorageType fusealign_weight_type_ = assets::TensorStorageType::Native;
    assets::TensorStorageType weight_type_ = assets::TensorStorageType::Native;
    core::AttentionPreference attention_ = core::AttentionPreference::Auto;
    bool mem_saver_ = false;
    runtime::RunMode mode_;
    runtime::VoiceTaskKind task_;
    std::string language_, transcription_mode_, transcript_;
    int64_t max_tokens_ = 256, hop_ = 416000, window_ = 480000;
    float aligner_segment_sec_ = 60.0f;
    bool seek_ = false, single_window_ = false, reach_back_ = false;
    int sample_rate_ = 16000;
    std::vector<float> audio_;
    std::vector<audio::AudioChunkSpan> chunks_;
    std::vector<std::string> words_;
    std::vector<CrisperWhisperWord> committed_;  // timing_method=forced_aligner/fusealign: every committed word, input seconds
    runtime::PartialTextPublisher publisher_;
    runtime::TaskResult result_;
    size_t next_chunk_ = 0;
    bool started_ = false;
    bool return_timestamps_ = false;
    bool forced_timing_ = false;
    bool fusealign_timing_ = false;
    std::chrono::steady_clock::time_point start_time_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_crisperwhisper_loader() {
    runtime::SpecBackedVoiceModelConfig<CrisperWhisperAssets> config;
    config.family = "crisperwhisper";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const CrisperWhisperAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<CrisperWhisperSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::crisperwhisper
