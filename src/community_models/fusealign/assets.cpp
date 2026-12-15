#include "engine/community_models/fusealign/model.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/model_spec/package.h"

#include <stdexcept>
#include <string>

namespace engine::community_models::fusealign {
namespace {

constexpr const char * kFamily = "fusealign";
constexpr const char * kFormat = "fusealign-gguf/1";

int64_t require_positive(const assets::GgufMetadata & meta, const char * key) {
    return meta.require_int(key, 1, int64_t{1} << 30);
}

[[noreturn]] void fail(const std::string & message) {
    throw std::runtime_error("FuseAlign checkpoint: " + message);
}

}  // namespace

std::shared_ptr<const FuseAlignAssets> load_fusealign_assets(const std::filesystem::path & model_root) {
    auto out = std::make_shared<FuseAlignAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(model_root, kFamily);
    out->weights = out->resources.open_tensor_source("weights");

    const assets::GgufMetadata meta(out->weights->source_path());
    if (meta.require_string("general.architecture") != "fusealign" || meta.require_string("fusealign.format") != kFormat) {
        fail(out->weights->source_path().string() + " is not a " + kFormat + " file");
    }
    auto & hp = out->hparams;
    hp.dim = require_positive(meta, "fusealign.dim");
    hp.n_layers = require_positive(meta, "fusealign.n_layers");
    hp.n_heads = require_positive(meta, "fusealign.n_heads");
    hp.ffn_dim = require_positive(meta, "fusealign.ffn_dim");
    hp.feat_dim = require_positive(meta, "fusealign.feat_dim");
    hp.patch_window = require_positive(meta, "fusealign.patch_window");
    hp.patch_hop = require_positive(meta, "fusealign.patch_hop");
    hp.n_upsample = meta.require_int("fusealign.n_upsample", 0, 16);
    hp.text_dim = require_positive(meta, "fusealign.text_dim");
    hp.rope_theta = meta.require_f32("fusealign.rope_theta");
    hp.presence_threshold = meta.require_f32("fusealign.presence_threshold");
    hp.max_text_bytes = require_positive(meta, "fusealign.max_text_bytes");
    hp.max_seconds = meta.require_f32("fusealign.max_seconds");

    auto & dia = out->dia;
    dia.hidden = require_positive(meta, "dia.hidden_size");
    dia.n_layers = require_positive(meta, "dia.num_layers");
    dia.n_heads = require_positive(meta, "dia.num_heads");
    dia.head_dim = require_positive(meta, "dia.head_dim");
    dia.intermediate = require_positive(meta, "dia.intermediate_size");
    dia.vocab = require_positive(meta, "dia.vocab_size");
    dia.max_positions = require_positive(meta, "dia.max_position_embeddings");
    dia.norm_eps = meta.require_f32("dia.norm_eps");
    dia.rope_theta = meta.require_f32("dia.rope_theta");

    // The graph relies on these: even head dims for RoPE, the Dia output feeding text_proj, byte ids below the
    // vocabulary, the transcript plus its two-token prefix within Dia's positions, and a whole number of output
    // frames per patch hop.
    if (hp.dim % hp.n_heads != 0 || (hp.dim / hp.n_heads) % 2 != 0 || dia.head_dim % 2 != 0 ||
        hp.text_dim != dia.hidden || dia.vocab < 256 || hp.max_text_bytes + 2 > dia.max_positions ||
        hp.patch_hop % (int64_t{1} << hp.n_upsample) != 0 || hp.patch_window < hp.patch_hop ||
        !(hp.max_seconds > 0.0F) || !(hp.presence_threshold >= 0.0F && hp.presence_threshold <= 1.0F) ||
        !(hp.rope_theta > 0.0F) || !(dia.rope_theta > 0.0F) || !(dia.norm_eps > 0.0F)) {
        fail("inconsistent hyperparameters in " + out->weights->source_path().string());
    }
    return out;
}

}  // namespace engine::community_models::fusealign
