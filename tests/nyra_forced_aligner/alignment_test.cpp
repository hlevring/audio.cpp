#include "engine/community_models/nyra_forced_aligner/alignment.h"
#include "engine/community_models/nyra_forced_aligner/frontend.h"
#include "engine/community_models/nyra_forced_aligner/text.h"
#include "engine/framework/io/json.h"
#include "test_assert.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace nfa = engine::community_models::nyra_forced_aligner;

using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

constexpr double kTimeTolerance = 1.0e-9;

void require_time(double actual, double expected, const std::string & label) {
    require(std::abs(actual - expected) < kTimeTolerance,
            label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

// Phones <eps>, SIL, a, b with one emitting state each; the pdf depends on the
// centre phone only; 1-D unit-variance Gaussians at 0 (SIL), 5 (a), -5 (b).
nfa::LanguageModel toy_model() {
    nfa::LanguageModel model;
    model.language = "da";
    model.g2p_kind = "nordic";
    model.frame_shift = 0.01;
    model.acoustic_scale = 1.0;
    model.beam_ladder = {{10.0, 1000.0}};
    model.id_to_phone = {"<eps>", "SIL", "a", "b"};
    for (size_t i = 0; i < model.id_to_phone.size(); ++i) {
        model.phone_to_id[model.id_to_phone[i]] = static_cast<int32_t>(i);
    }
    model.silence_id = 1;
    model.topology.resize(4);
    const float half = static_cast<float>(-std::log(0.5));
    for (int32_t phone = 1; phone < 4; ++phone) {
        model.topology[static_cast<size_t>(phone)] = {nfa::HmmState{0, {{0, 0.5}, {1, 0.5}}}};
        model.transitions[nfa::transition_key(phone, 0, phone - 1)] = nfa::TransitionCosts{half, half};
    }
    model.table_phones = 4;
    model.table_classes = 1;
    model.pdf_table.assign(64, -1);
    for (int32_t l = 0; l < 4; ++l) {
        for (int32_t c = 1; c < 4; ++c) {
            for (int32_t r = 0; r < 4; ++r) {
                model.pdf_table[static_cast<size_t>((l * 4 + c) * 4 + r)] = c - 1;
            }
        }
    }
    model.num_pdfs = 3;
    model.num_gaussians = 3;
    model.dim = 1;
    model.feature_dim = 1;
    const float means[] = {0.0F, 5.0F, -5.0F};
    for (const float mean : means) {
        model.gconsts.push_back(static_cast<float>(-0.5 * std::log(2.0 * 3.14159265358979323846) - 0.5 * mean * mean));
        model.means_invvars.push_back(mean);
        model.neg_half_inv_vars.push_back(-0.5F);
    }
    model.pdf_offsets = {0, 1, 2, 3};
    model.lexicon["hej"] = {{"a", "b"}};
    model.nst_lexicon["skærm"] = {"a"};
    model.nst_lexicon["optager"] = {"b"};
    model.nst_lexicon["s"] = {"a", "b"};
    return model;
}

std::vector<nfa::Token> toy_tokens() {
    return {nfa::Token{"a", "A", {{"a"}}, 0}, nfa::Token{"b", "B.", {{"b"}}, 1}};
}

void test_torch_randn() {
    const std::vector<double> seed20 = {
        0.48963454365730286, 0.5671587586402893, 1.5507452487945557, -0.35833540558815,
        -1.5368314981460571, 0.13376091420650482, -1.9383785724639893, 0.646371066570282,
        0.7650986909866333, -0.4083245098590851, -0.7131708264350891, -0.7575955986976624,
        0.3669933080673218, -0.8729515075683594, 1.686045527458191, 0.3176167607307434,
        -0.7787120938301086, 0.5548747181892395, 1.3396345376968384, 1.4768422842025757};
    const auto a = nfa::torch_randn(20, 20);
    require_eq(a.size(), seed20.size(), "randn(20) size");
    for (size_t i = 0; i < a.size(); ++i) {
        require_close(a[i], static_cast<float>(seed20[i]), 2.0e-6F, "randn(20, seed 20)[" + std::to_string(i) + "]");
    }
    const auto b = nfa::torch_randn(16, 7);
    require_close(b[0], -0.8201345205307007F, 2.0e-6F, "randn(16, seed 7)[0]");
    require_close(b[15], 1.090165138244629F, 2.0e-6F, "randn(16, seed 7)[15]");
    const auto c = nfa::torch_randn(33, 1234);
    require_close(c[0], -0.1117185652256012F, 2.0e-6F, "randn(33, seed 1234)[0]");
    require_close(c[16], 0.7988325953483582F, 2.0e-6F, "randn(33, seed 1234)[16]");
    require_close(c[32], -0.685702383518219F, 2.0e-6F, "randn(33, seed 1234)[32]");
}

void test_round_decimal() {
    require_time(nfa::round_decimal(35.2885, 3), 35.288, "round(35.2885, 3)");
    require_time(nfa::round_decimal(0.0005, 3), 0.001, "round(0.0005, 3)");
    require_time(nfa::round_decimal(2.675, 2), 2.67, "round(2.675, 2)");
    require_time(nfa::round_decimal(1.0000005, 6), 1.000001, "round(1.0000005, 6)");
    require_time(nfa::round_decimal(0.0015, 3), 0.002, "round(0.0015, 3)");
}

void test_word_keys() {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"Hej,", "hej"},
        {"ver-", "ver*"},
        {"skærm.optager", "skærm-optager"},
        {"«Hello»", "hello"},
        {"AI-powered", "ai-powered"},
        {"(det)", "det"},
        {"da'en", "da'en"},
        {"Kaffe!", "kaffe"},
        {"www.test.dk", "www-test-dk"},
    };
    for (const auto & [raw, expected] : cases) {
        const auto key = nfa::word_key(raw);
        require(key.has_value(), "word_key(" + raw + ") has a key");
        require_eq(*key, expected, "word_key(" + raw + ")");
    }
}

void test_nst_compounds() {
    const auto model = toy_model();
    const auto direct = nfa::nst_pronunciation(model, "optager");
    require(direct.has_value() && *direct == nfa::Pronunciation{"b"}, "nst lexicon word");
    const auto compound = nfa::nst_pronunciation(model, "skærmoptager");
    require(compound.has_value() && *compound == (nfa::Pronunciation{"a", "b"}), "nst head + tail");
    const auto linked = nfa::nst_pronunciation(model, "skærmsoptager");
    require(linked.has_value() && *linked == (nfa::Pronunciation{"a", "a", "b", "b"}), "nst head + link s + tail");
    const auto hyphen = nfa::nst_pronunciation(model, "skærm-optager*");
    require(hyphen.has_value() && *hyphen == (nfa::Pronunciation{"a", "b"}), "nst hyphen parts");
    require(!nfa::nst_pronunciation(model, "skærm-powered").has_value(), "unknown part leaves the word to eSpeak");
    require(!nfa::nst_pronunciation(model, "optag").has_value(), "short unknown word");
}

void test_tokenize_with_overrides() {
    const auto model = toy_model();
    const auto plain = nfa::tokenize_transcript(model, "Hej skærmoptager, zzz!");
    require_eq(plain.tokens.size(), size_t{2}, "lexicon + nst tokens");
    require_eq(plain.tokens[0].word, std::string("hej"), "lexicon key");
    require_eq(plain.tokens[1].original, std::string("skærmoptager,"), "original token kept");
    require_eq(plain.tokens[1].index, int32_t{1}, "token index");
    require_eq(plain.skipped.size(), size_t{1}, "unpronounceable token skipped");
    require_eq(plain.skipped[0], std::string("zzz!"), "skipped original");

    const auto overrides = nfa::parse_pronunciation_overrides(R"({"ZZZ": ["a", "b a"], "hej": "b"})", model);
    const auto with = nfa::tokenize_transcript(model, "Hej skærmoptager, zzz!", overrides);
    require_eq(with.tokens.size(), size_t{3}, "override adds a token");
    require(with.skipped.empty(), "nothing skipped with overrides");
    require(with.tokens[0].prons == nfa::PronunciationList{{"b"}}, "override replaces the lexicon");
    require(with.tokens[2].prons == (nfa::PronunciationList{{"a"}, {"b", "a"}}), "override alternatives");

    bool rejected = false;
    try {
        (void)nfa::parse_pronunciation_overrides(R"({"zzz": "a q"})", model);
    } catch (const std::exception &) {
        rejected = true;
    }
    require(rejected, "override with an unknown phone is rejected");
}

void test_decode_toy_utterance() {
    const auto model = toy_model();
    const auto tokens = toy_tokens();
    const std::vector<float> features = {0.0F, 0.0F, 5.0F, 5.0F, 5.0F, 0.0F, -5.0F, -5.0F, 0.0F};
    const auto graph = nfa::build_decode_graph(tokens, model);
    require(graph.unique_pdfs == std::vector<int32_t>{0, 1, 2}, "unique pdfs");
    const auto emissions = nfa::compute_emission_costs(model, features, 9, graph.unique_pdfs);
    std::vector<nfa::BeamAttempt> attempts;
    const auto path = nfa::decode_with_beam_ladder(graph, emissions, model.beam_ladder, &attempts);
    require(path.has_value(), "toy utterance decodes");
    require_eq(attempts.size(), size_t{1}, "first beam succeeds");

    const auto alignment = nfa::build_alignment(graph, *path, tokens, model, features, emissions);
    require_time(alignment.duration, 0.09, "duration");
    require_eq(alignment.words.size(), size_t{2}, "two words");
    require_eq(alignment.words[0].word, std::string("A"), "word text is the original token");
    require_time(alignment.words[0].start, 0.02, "A start");
    require_time(alignment.words[0].end, 0.05, "A end");
    require_time(alignment.words[1].start, 0.06, "B start");
    require_time(alignment.words[1].end, 0.08, "B end");
    require_eq(alignment.words[1].type, std::string("w"), "word type");
    require_close(static_cast<float>(alignment.words[0].confidence), 1.0F, 1.0e-6F, "best-pdf path confidence");
    require_eq(alignment.words[0].phones.size(), size_t{1}, "phones per word");
    require_eq(alignment.words[0].phones[0].phone, std::string("a"), "phone label");
    require_eq(alignment.silences.size(), size_t{3}, "silences around words");
}

void test_estimate_unknown_words() {
    const auto model = toy_model();
    const auto tokens = nfa::tokenize_transcript(model, "Hej zzz! [foo]", {}, nfa::UnknownWords::Estimate);
    require_eq(tokens.tokens.size(), size_t{2}, "unknown word kept");
    require(tokens.tokens[1].estimated && tokens.tokens[1].prons.empty(), "unknown word is estimated");
    require_eq(tokens.tokens[1].original, std::string("zzz!"), "estimated original");
    require_eq(tokens.skipped.size(), size_t{1}, "unknown tag still skipped");

    // SIL, estimated word over a/b frames, SIL, b, SIL.
    const std::vector<nfa::Token> sequence = {nfa::Token{"zzz", "zzz", {}, 0, true}, nfa::Token{"b", "B", {{"b"}}, 1}};
    const std::vector<float> features = {0.0F, 0.0F, 5.0F, 5.0F, -5.0F, 5.0F, 0.0F, -5.0F, -5.0F, 0.0F};
    const auto graph = nfa::build_decode_graph(sequence, model);
    const auto emissions = nfa::compute_emission_costs(model, features, 10, graph.unique_pdfs);
    const auto path = nfa::decode_with_beam_ladder(graph, emissions, model.beam_ladder);
    require(path.has_value(), "estimated word decodes");
    const auto alignment = nfa::build_alignment(graph, *path, sequence, model, features, emissions);
    require_eq(alignment.words.size(), size_t{2}, "two words");
    const auto & estimated = alignment.words[0];
    require(estimated.estimated, "estimated flag");
    require_time(estimated.start, 0.02, "estimated start");
    require_time(estimated.end, 0.06, "estimated end");
    require_close(static_cast<float>(estimated.confidence), 0.0F, 0.0F, "estimated confidence");
    require(estimated.phones.empty(), "estimated word has no phones");
    require(!alignment.words[1].estimated, "known word not estimated");
    require_time(alignment.words[1].start, 0.07, "known word start");
    require_time(alignment.words[1].end, 0.09, "known word end");
}

void test_decode_failure_exhausts_ladder() {
    const auto model = toy_model();
    const auto tokens = toy_tokens();
    const std::vector<float> features = {5.0F};
    const auto graph = nfa::build_decode_graph(tokens, model);
    const auto emissions = nfa::compute_emission_costs(model, features, 1, graph.unique_pdfs);
    std::vector<nfa::BeamAttempt> attempts;
    const auto path = nfa::decode_with_beam_ladder(graph, emissions, model.beam_ladder, &attempts);
    require(!path.has_value(), "two words cannot fit one frame");
    require_eq(attempts.size(), size_t{2}, "every wider beam is tried");
}

void test_boundary_correction() {
    nfa::Alignment alignment;
    alignment.duration = 5.0;
    nfa::AlignedWord w0;
    w0.start = 1.0;
    w0.end = 2.0;
    w0.phones = {{"a", 1.0, 1.5}, {"b", 1.5, 2.0}};
    nfa::AlignedWord w1;
    w1.start = 2.0;
    w1.end = 3.0;
    w1.phones = {{"a", 2.0, 3.0}};
    nfa::AlignedWord w2;
    w2.start = 3.5;
    w2.end = 4.0;
    w2.phones = {{"b", 3.5, 4.0}};
    alignment.words = {w0, w1, w2};
    alignment.silences = {{"SIL", 3.0, 3.5}, {"SIL", 4.0, 5.0}};
    nfa::apply_boundary_correction(alignment, nfa::BoundaryCorrection{0.1, 0.2, 0.05});

    const auto & words = alignment.words;
    require_time(words[0].start, 0.9, "pause-adjacent start moves earlier");
    require_time(words[0].end, 1.95, "junction moves by junction_s");
    require_time(words[1].start, 1.95, "junction shared by the next word");
    require_time(words[1].end, 2.8, "pause-adjacent end moves earlier");
    require_time(words[2].start, 3.4, "start after pause");
    require_time(words[2].end, 3.8, "final end before pause");
    require_time(words[0].phones[0].start, 0.9, "first phone follows the word start");
    require_time(words[0].phones[1].end, 1.95, "last phone follows the word end");
    require_eq(alignment.silences.size(), size_t{2}, "silences kept");
    require_time(alignment.silences[0].start, 2.8, "silence start follows word end");
    require_time(alignment.silences[0].end, 3.4, "silence end follows word start");
    require_time(alignment.silences[1].start, 3.8, "trailing silence start");
    require_time(alignment.silences[1].end, 5.0, "trailing silence end");
}

void test_upsample_lead_context() {
    nfa::LanguageModel model;
    nfa::ChainOp identity;
    identity.kind = nfa::ChainOp::Kind::Linear;
    identity.linear = nfa::LinearProjection{1, 1, {1.0F}, {0.0F}};
    model.feature_chain = {identity};
    model.feature_dim = 1;
    const std::vector<float> frames = {2.0F, 4.0F};

    const auto plain = nfa::project_features(frames, 2, 1, 4, model);
    const std::vector<float> expected_plain = {2.0F, 2.5F, 3.5F, 4.0F};
    const float context = 0.0F;
    const auto padded = nfa::project_features(frames, 2, 1, 4, model, 1, &context);
    const std::vector<float> expected_padded = {1.5F, 2.5F, 3.5F, 4.0F};
    for (size_t i = 0; i < 4; ++i) {
        require_close(plain[i], expected_plain[i], 1.0e-6F, "upsample row " + std::to_string(i));
        require_close(padded[i], expected_padded[i], 1.0e-6F, "upsample with lead context row " + std::to_string(i));
    }
}

void test_wavlm_backbone_config() {
    const auto config = nfa::parse_backbone_config(engine::io::json::parse(R"({
        "model_type": "wavlm", "hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_buckets": 320, "max_bucket_distance": 800,
        "num_conv_pos_embeddings": 128, "num_conv_pos_embedding_groups": 16, "layer_norm_eps": 1e-5,
        "conv_dim": [512, 512, 512, 512, 512, 512, 512], "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
        "conv_stride": [5, 2, 2, 2, 2, 2, 2], "feat_extract_norm": "layer", "do_stable_layer_norm": true})"));
    require(config.kind == nfa::BackboneKind::Wavlm, "wavlm backbone kind");
    require_eq(config.hidden_size, int64_t{1024}, "wavlm hidden size");
    require(config.wavlm.conv_feature_layer_norm && config.wavlm.transformer_layer_norm_first, "wavlm-large norms");
    require_eq(config.wavlm.max_distance, int64_t{800}, "wavlm bucket distance");
}

}  // namespace

int main() {
    try {
        test_torch_randn();
        test_round_decimal();
        test_word_keys();
        test_nst_compounds();
        test_tokenize_with_overrides();
        test_decode_toy_utterance();
        test_estimate_unknown_words();
        test_decode_failure_exhausts_ladder();
        test_boundary_correction();
        test_upsample_lead_context();
        test_wavlm_backbone_config();
        std::cout << "nyra_forced_aligner_alignment_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "nyra_forced_aligner_alignment_test: %s\n", error.what());
        return 1;
    }
}
