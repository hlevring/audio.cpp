#pragma once

#include "engine/community_models/nyra_forced_aligner/model.h"
#include "engine/community_models/nyra_forced_aligner/text.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

// State-level decode graph: emitting states with a self-loop cost, forward
// arcs between states, entry states and final states with exit costs.
struct DecodeGraph {
    std::vector<int32_t> pdf;
    std::vector<float> self_cost;
    std::vector<int32_t> arc_src;
    std::vector<int32_t> arc_dst;
    std::vector<float> arc_cost;
    std::vector<int32_t> start_states;
    std::vector<int32_t> final_states;
    std::vector<float> final_costs;
    std::vector<int32_t> state_token;  // -1: optional silence between words
    std::vector<int32_t> state_phone;
    std::vector<int32_t> state_instance;
    std::vector<int32_t> unique_pdfs;  // sorted
    std::vector<int32_t> pdf_compact;  // per state, index into unique_pdfs
};

// Words in order, each a chain of its pronunciation's phones (alternatives
// in parallel), optional repeatable silence at every word junction, full
// triphone context across junctions, phones expanded to their HMM states.
// An estimated token becomes a loop of one or more speech phones in silence
// context, with a log(phone count) cost per phone.
DecodeGraph build_decode_graph(const std::vector<Token> & tokens, const LanguageModel & model);

struct EmissionCosts {
    int64_t frames = 0;
    int64_t pdfs = 0;
    std::vector<float> costs;          // [frames, pdfs]: -acoustic_scale * loglike of unique_pdfs
    std::vector<float> best_loglike;   // [frames]: best loglike over every pdf of the model
};

// Diagonal-GMM log-likelihood of one pdf for one feature frame.
double pdf_loglike(const LanguageModel & model, const float * frame, int32_t pdf);

// Scores every frame on up to `threads` CPU threads.
EmissionCosts compute_emission_costs(
    const LanguageModel & model,
    const std::vector<float> & features,
    int64_t frames,
    const std::vector<int32_t> & unique_pdfs,
    int threads = 1);

// Active-set beam Viterbi with the reference's (numba decoder's) visiting
// order and tie-breaking. nullopt when the beam prunes every path.
std::optional<std::vector<int32_t>> viterbi_decode(const DecodeGraph & graph, const EmissionCosts & emissions, double beam);

struct BeamAttempt {
    double beam = 0.0;
    bool succeeded = false;
};

// Tries the model's beam ladder; a beam that failed rules out every narrower one.
std::optional<std::vector<int32_t>> decode_with_beam_ladder(
    const DecodeGraph & graph,
    const EmissionCosts & emissions,
    const std::vector<std::vector<double>> & ladder,
    std::vector<BeamAttempt> * attempts = nullptr);

struct AlignedPhone {
    std::string phone;
    double start = 0.0;
    double end = 0.0;
};

struct AlignedWord {
    std::string word;
    double start = 0.0;
    double end = 0.0;
    std::string type;  // w word, f filler, s sound event, c cut-off
    double confidence = 0.0;
    bool estimated = false;  // no pronunciation: confidence 0 and no phones
    std::vector<AlignedPhone> phones;
};

struct Alignment {
    std::vector<AlignedWord> words;
    std::vector<AlignedPhone> silences;
    std::vector<std::string> skipped;
    double duration = 0.0;
};

// State path -> words with phone segments, word types and confidences
// (exp(-mean per-frame gap to the best pdf / 10)).
Alignment build_alignment(
    const DecodeGraph & graph,
    const std::vector<int32_t> & path,
    const std::vector<Token> & tokens,
    const LanguageModel & model,
    const std::vector<float> & features,
    const EmissionCosts & emissions);

// boundary.py: per-model offsets for pause-adjacent word edges and junctions.
void apply_boundary_correction(Alignment & alignment, const BoundaryCorrection & correction);

// Python round(value, digits): the decimal nearest the exact binary value.
double round_decimal(double value, int digits);

}  // namespace engine::community_models::nyra_forced_aligner
