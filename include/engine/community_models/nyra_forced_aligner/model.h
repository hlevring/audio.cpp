#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/speech_encoders/wav2vec2_encoder.h"
#include "engine/framework/modules/speech_encoders/wavlm_encoder.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

using Pronunciation = std::vector<std::string>;
using PronunciationList = std::vector<Pronunciation>;

// meta.json "frontend": how the backbone turns audio into frames.
struct FrontendSpec {
    std::vector<int64_t> layers;
    float dither = 0.0F;
    int64_t lead_pad_samples = 0;
    bool wave_norm = true;
    // English WavLM models: the 10 ms upsampling runs before the lead-pad
    // frames are dropped, so the first frame blends in the last pad frame.
    bool upsample_with_pad = false;
};

enum class BackboneKind {
    Wav2Vec2,  // XLS-R, multilingual models
    Wavlm,     // WavLM-large, English models
};

struct BackboneConfig {
    BackboneKind kind = BackboneKind::Wav2Vec2;
    int64_t hidden_size = 0;
    int64_t num_hidden_layers = 0;
    modules::Wav2Vec2EncoderConfig wav2vec2;
    modules::WavlmEncoderConfig wavlm;
};

struct LinearProjection {
    int64_t in_features = 0;
    int64_t out_features = 0;
    std::vector<float> weight;  // [out_features, in_features]
    std::vector<float> bias;    // [out_features]
};

struct ChainOp {
    enum class Kind {
        Cmvn,
        Linear,
    };
    Kind kind = Kind::Cmvn;
    LinearProjection linear;
};

struct HmmState {
    int32_t pdf_class = 0;
    std::vector<std::pair<int32_t, double>> transitions;  // (destination state, probability)
};

struct TransitionCosts {
    float self_cost = 0.0F;
    float forward_cost = 0.0F;
};

struct BoundaryCorrection {
    double start_after_pause_s = 0.0;
    double end_before_pause_s = 0.0;
    double junction_s = 0.0;
};

// One language folder of a package: GMM-HMM acoustic model,
// feature projection and pronunciation data.
struct LanguageModel {
    std::string language;
    std::string variant;
    std::string g2p_kind;  // empty: the English lexicon + phone_map path
    double frame_shift = 0.01;
    double acoustic_scale = 0.1;
    std::vector<std::vector<double>> beam_ladder;
    FrontendSpec frontend;
    std::vector<ChainOp> feature_chain;
    int64_t feature_dim = 0;

    std::unordered_map<std::string, int32_t> phone_to_id;
    std::vector<std::string> id_to_phone;
    int32_t silence_id = 0;
    std::vector<std::vector<HmmState>> topology;  // by phone id; empty for <eps>

    // Diagonal GMMs: gaussians [pdf_offsets[p], pdf_offsets[p + 1]) belong to pdf p.
    int64_t num_pdfs = 0;
    int64_t num_gaussians = 0;
    int64_t dim = 0;
    std::vector<float> gconsts;
    std::vector<float> means_invvars;      // [num_gaussians, dim]
    std::vector<float> neg_half_inv_vars;  // [num_gaussians, dim], -0.5 * inv_vars
    std::vector<int64_t> pdf_offsets;

    // Context-dependency table [phone, phone, phone, pdf_class] -> pdf (-1: none).
    int64_t table_phones = 0;
    int64_t table_classes = 0;
    std::vector<int32_t> pdf_table;
    std::unordered_map<uint64_t, TransitionCosts> transitions;  // key: (phone, hmm_state, pdf)

    std::unordered_map<std::string, PronunciationList> lexicon;
    std::map<std::string, std::string> sound_tags;  // tag as written in meta.json -> unit
    std::vector<std::string> filler_tags;           // lower case
    std::unordered_map<std::string, Pronunciation> manual_pronunciations;  // English phone_map.json
    std::unordered_map<std::string, Pronunciation> nst_lexicon;            // nordic G2P data
    std::optional<BoundaryCorrection> boundary_correction;

    [[nodiscard]] int32_t pdf_for(int32_t left, int32_t center, int32_t right, int32_t pdf_class) const;
    [[nodiscard]] const TransitionCosts & transition_costs(int32_t phone, int32_t hmm_state, int32_t pdf) const;
    [[nodiscard]] bool has_phone(const std::string & phone) const;
};

// Key of LanguageModel::transitions.
uint64_t transition_key(int64_t phone, int64_t hmm_state, int64_t pdf);

struct LanguageEntry {
    std::string code;
    std::string path;
    std::string name;
    std::string status;
};

struct NyraForcedAlignerAssets {
    assets::ResourceBundle resources;
    BackboneConfig backbone_config;
    std::map<std::string, LanguageEntry> languages;
    std::shared_ptr<const assets::TensorSource> backbone_weights;
    std::shared_ptr<const assets::TensorSource> language_weights;
};

// Normalises a language code the way the reference does ("da-DK" -> "da").
std::string normalize_language_code(const std::string & language);

// transformers config.json of the backbone: model_type wav2vec2 or wavlm.
BackboneConfig parse_backbone_config(const io::json::Value & config);

// Builds one language from its folder and the "<code>.<array>" tensors of
// `weights`; the folder holds meta.json, lexicon.txt and the optional
// boundary_correction.json, phone_map.json, g2p.json (+ its lexicon file).
std::shared_ptr<const LanguageModel> load_language_model(
    const std::filesystem::path & language_dir,
    const std::string & code,
    const assets::TensorSource & weights,
    const BackboneConfig & backbone);

std::shared_ptr<const NyraForcedAlignerAssets> load_nyra_forced_aligner_assets(const std::filesystem::path & model_root);

std::shared_ptr<const LanguageModel> load_language_model(
    const NyraForcedAlignerAssets & assets,
    const std::string & language);

}  // namespace engine::community_models::nyra_forced_aligner
