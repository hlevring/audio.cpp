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

// Long-form seek planning (audio_chunk_mode=auto). Positions are 16 kHz samples of the input; word times are seconds
// from the window start. Kept apart from the session so it can be checked on synthetic windows.
struct CrisperWhisperSeekWindow {
    int64_t start = 0, samples = 0;     // the window decoded
    int64_t input_samples = 0;          // the whole recording
    int64_t window_samples = 480000;    // the full window length (audio_chunk_duration_sec)
    int64_t overlap_samples = 64000;    // audio_chunk_overlap_sec: caps the margin left to the next window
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
