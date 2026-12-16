#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/attention_fallback.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/speech_encoders/whisper_embedding.h"
#include "engine/framework/modules/transformers/transformer_blocks.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::crisperwhisper {

struct CrisperWhisperAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> source;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer;
    modules::WhisperEmbeddingConfig encoder;
    int64_t decoder_layers = 0, decoder_heads = 0, decoder_ffn = 0;
    int64_t vocabulary_size = 0, max_positions = 0;
    int32_t eos = 0;
    std::vector<int32_t> suppress;
    std::vector<bool> control_tokens;
    std::vector<std::pair<int64_t, int64_t>> alignment_heads;

    std::vector<int32_t> prompt(const std::string & language, const std::string & mode,
                                const std::string & context = {}, const std::string & transcript = {}) const;
    std::string decode_text(const std::vector<int32_t> & tokens) const;
};

struct CrisperWhisperWeights {
    std::unique_ptr<core::BackendWeightStore> store;
    modules::WhisperEmbeddingWeights encoder;
    std::vector<modules::TransformerDecoderBlockWeights> decoder;
    core::TensorValue embedding, positions;
    modules::NormWeights decoder_norm;
};

struct CrisperWhisperWord {
    std::string text;
    double start = -1.0, end = -1.0;
};

struct CrisperWhisperDecodeResult {
    std::vector<int32_t> tokens;
    std::vector<float> attention;
    audio::WhisperLogMelFeatures features;
    std::vector<CrisperWhisperWord> words;
    bool reached_eos = false;
    double stop_probability = -1.0;
};

std::vector<CrisperWhisperWord> align_words(const CrisperWhisperAssets & assets,
    const CrisperWhisperDecodeResult & decoded, const std::string & language);
std::vector<CrisperWhisperWord> align_transcript(const std::string & text,
    const std::vector<CrisperWhisperWord> & hypothesis, double duration);

// timing_method=forced_aligner: the committed words re-timed by the nyra forced aligner, as
// crisperwhisper.alignment.ForcedAligner.refine does. Times are seconds of the input.
struct CrisperWhisperPhone {
    std::string phone;
    double start = 0.0, end = 0.0;
};

// One word of the aligner output: a whitespace piece of the transcript as written, in transcript order.
// The aligner leaves out only pieces it cannot pronounce.
struct CrisperWhisperAlignedPiece {
    std::string text;
    double start = 0.0, end = 0.0;
    float confidence = 0.0f;
    bool estimated = false;  // no pronunciation: timed as any sequence of speech phones
    std::string kind;        // word, filler, sound or cutoff
    std::vector<CrisperWhisperPhone> phones;
};

struct CrisperWhisperTimedWord {
    std::string text;
    double start = 0.0, end = 0.0;
    float confidence = 0.0f;
    bool forced = false;  // false: no aligner output, the attention timing clamped between the aligned neighbours
    bool estimated = false;
    std::string kind;
    std::vector<CrisperWhisperPhone> phones;
};

// One output word per input word. A word gets the span of its pieces and their lowest confidence; a word
// without pieces keeps its attention timing (start < 0: none) inside the gap left by its neighbours. A piece is
// a whitespace-separated part of a word, or with words_inside_pieces (Japanese, which the aligner splits into
// MeCab words) a run of text inside one. Throws when the pieces do not follow the words.
std::vector<CrisperWhisperTimedWord> retime_words(const std::vector<CrisperWhisperWord> & words,
    const std::vector<CrisperWhisperAlignedPiece> & aligned, bool words_inside_pieces = false);

// A run of committed words the forced aligner times on its own slice of the input, so a long input is aligned in
// bounded pieces and a failure costs only its own run. The slice also holds context words on both sides, whose
// timings are dropped: attention timings around a long pause can put a word on the wrong side of it, and the
// aligner pulls the first word of a slice towards its edge.
struct CrisperWhisperAlignmentSegment {
    size_t first = 0, count = 0;                  // the words this segment times
    size_t context_first = 0, context_count = 0;  // the words aligned on the slice: these plus their context
    double start = 0.0, end = 0.0;                // the slice, input seconds
};

// Context reaches at least this far past the far side of the pause between two runs.
constexpr double kAlignmentContextSec = 10.0;

// An input of at most 1.5 x target_sec (or target_sec <= 0) is one segment. Otherwise each run ends at the widest
// pause whose middle lies 0.5 to 1.5 x target_sec after the previous cut, or at the first pause past that when
// there is none. A slice edge lies in the middle of the widest pause between kAlignmentContextSec and twice that
// past the run's cut pause, or the nearest pause beyond, or the input edge. Only a pause between two words with
// attention timings is used.
std::vector<CrisperWhisperAlignmentSegment> plan_alignment_segments(
    const std::vector<CrisperWhisperWord> & words, double duration, double target_sec);

// Every word timed by the segment that owns it: aligned[i] holds retime_words of segment i's context words, or no
// value when its alignment failed, which keeps attention timings for its words. Aligned words are kept in order
// across segments, and words without aligner output are clamped between their aligned neighbours.
std::vector<CrisperWhisperTimedWord> merge_aligned_segments(const std::vector<CrisperWhisperWord> & words,
    const std::vector<CrisperWhisperAlignmentSegment> & segments,
    const std::vector<std::optional<std::vector<CrisperWhisperTimedWord>>> & aligned);

// timing_method=fusealign: the committed words re-timed by FuseAlign (community family fusealign), which aligns
// clips of at most 30 s and 1022 transcript bytes from audio and text alone.
//
// The token FuseAlign reads for a word: [UH]/[UM] become "uh"/"um"; other [..] sound tags, and words that are only
// punctuation or symbols, get none and keep their attention timing; any other word loses its leading and trailing
// punctuation and symbols (Unicode P* and S*), which FuseAlign otherwise stretches across a neighbouring pause.
std::optional<std::string> fusealign_token(const std::string & word);
// Non-overlapping runs of words, each aligned on its own slice of the input. Only words with a token count: a run
// spans at most max_sec of their attention time (a single longer word stays one run) and max_bytes of their tokens
// joined by spaces; each cut is the widest gap between two tokens in the second half of the run. Words without a
// token go with the run before them. The slice reaches min(1 s, half the gap) into the gaps around the run's tokens.
// Words without attention timing take the end of the previous timed token.
std::vector<CrisperWhisperAlignmentSegment> plan_fusealign_segments(const std::vector<CrisperWhisperWord> & words,
    const std::vector<std::optional<std::string>> & tokens, double duration, double max_sec, size_t max_bytes);
// After merge_aligned_segments: a sound tag ([..]) left with attention timing gets at least 150 ms where its
// neighbours leave room, then every word starts no earlier than the previous one ends.
void finish_fusealign_timing(std::vector<CrisperWhisperTimedWord> & words, double duration);
// Long-form seek planning (audio_chunk_mode=auto and auto_overlap). Positions are 16 kHz samples of the input; word
// times are seconds from the window start. Kept apart from the session so it can be checked on synthetic windows.
struct CrisperWhisperSeekWindow {
    int64_t start = 0, samples = 0;     // the window decoded
    int64_t input_samples = 0;          // the whole recording
    int64_t window_samples = 480000;    // the full window length (audio_chunk_duration_sec)
    int64_t overlap_samples = 64000;    // audio_chunk_overlap_sec: caps the margin left to the next window
    bool reach_back = false;            // auto_overlap: next start is overlap_samples before the last kept word's end
    bool reached_eos = false;
    const std::vector<CrisperWhisperWord> * words = nullptr;
    const std::vector<uint8_t> * speech = nullptr;  // per 10 ms frame of the window: 1 where there is speech energy
};

struct CrisperWhisperSeekPlan {
    size_t keep = 0;                    // words to commit
    std::optional<int64_t> next_start;  // no value: the recording is done
};

CrisperWhisperSeekPlan plan_seek_window(const CrisperWhisperSeekWindow & window);
// Frames above the speech-energy threshold the runtime's early end-of-text check uses (mean log-mel per frame
// above the 10th percentile plus 20 % of the 10..95 percentile range).
std::vector<uint8_t> speech_frames(const audio::WhisperLogMelFeatures & features);

std::shared_ptr<const CrisperWhisperAssets> load_assets(const std::filesystem::path & path);
std::unique_ptr<CrisperWhisperWeights> load_weights(
    const CrisperWhisperAssets & assets, core::ExecutionContext & execution, assets::TensorStorageType type);

// Whether the encoder self-attention runs through ggml_flash_attn_ext (session option crisperwhisper.attention).
// flash forces it and eager keeps the explicit matmul + softmax graph. auto takes flash where
// core::resolve_flash_attention() allows it and the backend reports the op for the encoder's shapes.
bool encoder_uses_flash_attention(ggml_backend_t backend, const modules::WhisperEmbeddingConfig & encoder,
    core::AttentionPreference preference);

// Encoder GELU for a backend: the vectorized approximate erf (ggml_gelu_erf_approx) on the CPU backend, which is the
// only backend with that kernel, and exact erf everywhere else.
modules::GeluApproximation encoder_gelu(core::BackendType backend);

class CrisperWhisperEncoderDecoderRuntime {
public:
    CrisperWhisperEncoderDecoderRuntime(const CrisperWhisperAssets & assets,
        const CrisperWhisperWeights & weights, core::ExecutionContext & execution,
        core::AttentionPreference encoder_attention = core::AttentionPreference::Auto);
    ~CrisperWhisperEncoderDecoderRuntime();
    CrisperWhisperDecodeResult transcribe(const std::vector<float> & samples,
        const std::vector<int32_t> & prompt, int64_t max_tokens,
        const std::string & language, double recovery_tail_sec = 0.0,
        const std::vector<int32_t> & sibling_prompt = {});

private:
    struct Graphs;
    const CrisperWhisperAssets & assets_;
    const CrisperWhisperWeights & weights_;
    core::ExecutionContext & execution_;
    core::AttentionPreference encoder_attention_;
    audio::WhisperLogMelExtractor frontend_;
    std::unique_ptr<Graphs> graphs_;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_crisperwhisper_loader();

}  // namespace engine::models::crisperwhisper
