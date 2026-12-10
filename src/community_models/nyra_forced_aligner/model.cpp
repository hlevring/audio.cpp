#include "engine/community_models/nyra_forced_aligner/model.h"

#include "engine/framework/io/text.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace engine::community_models::nyra_forced_aligner {

namespace {

using engine::io::json::Value;

constexpr int64_t kHopSamples = 320;
constexpr int64_t kReceptiveField = 400;
// transition_key packs phone ids into 24 bits.
constexpr int64_t kMaxPhoneId = int64_t{1} << 16;

std::string read_file(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("nyra forced aligner cannot read " + path.string());
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::vector<std::string> split_ascii_whitespace(const std::string & line) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) {
            ++i;
        }
        size_t j = i;
        while (j < line.size() && !std::isspace(static_cast<unsigned char>(line[j]))) {
            ++j;
        }
        if (j > i) {
            out.push_back(line.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

template <typename Fn>
void for_each_line(const std::string & text, Fn && fn) {
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string line = text.substr(start, end - start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        fn(line);
        start = end + 1;
    }
}

std::vector<int64_t> read_int_tensor(const assets::TensorSource & weights, const std::string & name) {
    const auto raw = weights.require_tensor_data(name);
    const ggml_type type = assets::ggml_type_for_tensor_dtype(raw.metadata.dtype);
    std::vector<int64_t> out;
    if (type == GGML_TYPE_I32) {
        out.resize(raw.bytes.size() / sizeof(int32_t));
        for (size_t i = 0; i < out.size(); ++i) {
            int32_t value = 0;
            std::memcpy(&value, raw.bytes.data() + i * sizeof(int32_t), sizeof(int32_t));
            out[i] = value;
        }
    } else if (type == GGML_TYPE_I64) {
        out.resize(raw.bytes.size() / sizeof(int64_t));
        std::memcpy(out.data(), raw.bytes.data(), out.size() * sizeof(int64_t));
    } else {
        throw std::runtime_error("nyra forced aligner tensor " + name + " must be int32 or int64, got " + raw.metadata.dtype);
    }
    return out;
}

std::vector<float> read_f32_tensor(const assets::TensorSource & weights, const std::string & name, size_t expected) {
    auto values = weights.require_f32(name);
    if (values.size() != expected) {
        throw std::runtime_error("nyra forced aligner tensor " + name + " has " + std::to_string(values.size()) +
                                 " values, expected " + std::to_string(expected));
    }
    return values;
}

Pronunciation split_phones(const std::string & value) {
    return split_ascii_whitespace(value);
}

void parse_topology(const Value & meta, LanguageModel & model) {
    model.topology.assign(model.id_to_phone.size(), {});
    for (const auto & entry : meta.require("topology").as_array()) {
        std::vector<HmmState> states;
        for (const auto & state_value : entry.require("states").as_array()) {
            HmmState state;
            state.pdf_class = static_cast<int32_t>(state_value.require("pdf_class").as_i64());
            if (state.pdf_class < 0) {
                throw std::runtime_error("nyra forced aligner topology pdf_class must be non-negative");
            }
            for (const auto & transition : state_value.require("transitions").as_array()) {
                const auto & pair = transition.as_array();
                if (pair.size() != 2) {
                    throw std::runtime_error("nyra forced aligner topology transition must be [dest, prob]");
                }
                state.transitions.emplace_back(static_cast<int32_t>(pair[0].as_i64()), pair[1].as_number());
            }
            states.push_back(std::move(state));
        }
        for (const auto & phone : entry.require("phones").as_array()) {
            const int64_t id = phone.as_i64();
            if (id <= 0 || id >= static_cast<int64_t>(model.topology.size())) {
                throw std::runtime_error("nyra forced aligner topology names unknown phone id " + std::to_string(id));
            }
            model.topology[static_cast<size_t>(id)] = states;
        }
    }
}

void parse_frontend(const Value & meta, LanguageModel & model) {
    const auto * frontend = meta.find("frontend");
    if (frontend == nullptr) {
        throw std::runtime_error("nyra forced aligner supports the multilingual models only (meta.json has no frontend)");
    }
    for (const auto & layer : frontend->require("layers").as_array()) {
        model.frontend.layers.push_back(layer.as_i64());
    }
    if (model.frontend.layers.empty()) {
        throw std::runtime_error("nyra forced aligner frontend.layers must not be empty");
    }
    if (const auto * frames = frontend->find("frames"); frames != nullptr && frames->as_string() != "upsample2") {
        throw std::runtime_error("nyra forced aligner supports frontend.frames=upsample2 only, got " + frames->as_string());
    }
    if (const auto * dither = frontend->find("dither")) {
        model.frontend.dither = dither->as_f32();
    }
    model.frontend.lead_pad_samples = 12 * kHopSamples;
    if (const auto * lead = frontend->find("lead_pad_samples")) {
        model.frontend.lead_pad_samples = lead->as_i64();
    }
    if (model.frontend.lead_pad_samples < 0 || model.frontend.lead_pad_samples % kHopSamples != 0) {
        throw std::runtime_error("nyra forced aligner lead_pad_samples must be a non-negative multiple of 320");
    }
    if (const auto * wave_norm = frontend->find("wave_norm")) {
        model.frontend.wave_norm = wave_norm->as_bool();
    }
}

void parse_feature_chain(const Value & meta, const std::string & code, const assets::TensorSource & weights,
                         int64_t input_dim, LanguageModel & model) {
    int64_t dim = input_dim;
    for (const auto & op : meta.require("feature_chain").as_array()) {
        const std::string kind = op.require("op").as_string();
        ChainOp chain_op;
        if (kind == "cmvn") {
            chain_op.kind = ChainOp::Kind::Cmvn;
        } else if (kind == "linear") {
            chain_op.kind = ChainOp::Kind::Linear;
            const std::string weight_name = code + "." + op.require("W").as_string();
            const std::string bias_name = code + "." + op.require("b").as_string();
            chain_op.linear.bias = weights.require_f32(bias_name);
            chain_op.linear.out_features = static_cast<int64_t>(chain_op.linear.bias.size());
            chain_op.linear.in_features = dim;
            chain_op.linear.weight = read_f32_tensor(
                weights, weight_name, static_cast<size_t>(chain_op.linear.out_features * dim));
            dim = chain_op.linear.out_features;
        } else {
            throw std::runtime_error("nyra forced aligner feature chain op '" + kind + "' is not supported");
        }
        model.feature_chain.push_back(std::move(chain_op));
    }
    model.feature_dim = dim;
}

void parse_gmm(const std::string & code, const assets::TensorSource & weights, LanguageModel & model) {
    const auto offsets = read_int_tensor(weights, code + ".pdf_offsets");
    if (offsets.size() < 2 || offsets.front() != 0) {
        throw std::runtime_error("nyra forced aligner pdf_offsets is malformed");
    }
    model.pdf_offsets = offsets;
    model.num_pdfs = static_cast<int64_t>(offsets.size()) - 1;
    model.num_gaussians = offsets.back();
    model.gconsts = read_f32_tensor(weights, code + ".gconsts", static_cast<size_t>(model.num_gaussians));
    model.dim = model.feature_dim;
    const size_t matrix = static_cast<size_t>(model.num_gaussians * model.dim);
    model.means_invvars = read_f32_tensor(weights, code + ".means_invvars", matrix);
    model.neg_half_inv_vars = read_f32_tensor(weights, code + ".inv_vars", matrix);
    for (auto & value : model.neg_half_inv_vars) {
        value *= -0.5F;
    }
    for (size_t p = 1; p < offsets.size(); ++p) {
        if (offsets[p] < offsets[p - 1]) {
            throw std::runtime_error("nyra forced aligner pdf_offsets must be non-decreasing");
        }
    }
}

void parse_transition_model(const std::string & code, const assets::TensorSource & weights, LanguageModel & model) {
    const auto table = read_int_tensor(weights, code + ".pdf_table");
    const int64_t phones = static_cast<int64_t>(model.id_to_phone.size());
    int64_t classes = 0;
    for (const auto & states : model.topology) {
        for (const auto & state : states) {
            classes = std::max<int64_t>(classes, state.pdf_class + 1);
        }
    }
    if (static_cast<int64_t>(table.size()) != phones * phones * phones * classes) {
        throw std::runtime_error("nyra forced aligner pdf_table size does not match phones^3 x pdf classes");
    }
    model.table_phones = phones;
    model.table_classes = classes;
    model.pdf_table.resize(table.size());
    std::transform(table.begin(), table.end(), model.pdf_table.begin(), [&](int64_t pdf) {
        if (pdf < -1 || pdf >= model.num_pdfs) {
            throw std::runtime_error("nyra forced aligner pdf_table entry " + std::to_string(pdf) + " is out of range");
        }
        return static_cast<int32_t>(pdf);
    });

    const auto tuples = read_int_tensor(weights, code + ".tuples");
    const auto state2id = read_int_tensor(weights, code + ".state2id");
    const auto log_probs = weights.require_f32(code + ".log_probs");
    if (tuples.size() % 4 != 0) {
        throw std::runtime_error("nyra forced aligner tuples must be [n, 4]");
    }
    const size_t n = tuples.size() / 4;
    if (state2id.size() < n + 2) {
        throw std::runtime_error("nyra forced aligner state2id is shorter than the transition states");
    }
    for (size_t ts = 0; ts < n; ++ts) {
        const int64_t phone = tuples[ts * 4];
        const int64_t hmm_state = tuples[ts * 4 + 1];
        const int64_t forward_pdf = tuples[ts * 4 + 2];
        if (forward_pdf != tuples[ts * 4 + 3]) {
            throw std::runtime_error("nyra forced aligner: forward/self-loop pdfs differ; not supported");
        }
        if (forward_pdf < 0 || forward_pdf >= model.num_pdfs) {
            throw std::runtime_error("nyra forced aligner transition tuple names pdf " + std::to_string(forward_pdf) +
                                     " out of range");
        }
        if (phone <= 0 || phone >= phones || model.topology[static_cast<size_t>(phone)].empty() ||
            hmm_state < 0 || hmm_state >= static_cast<int64_t>(model.topology[static_cast<size_t>(phone)].size())) {
            throw std::runtime_error("nyra forced aligner transition tuple names an unknown phone state");
        }
        const int64_t first_tid = state2id[ts + 1];
        const auto & transitions = model.topology[static_cast<size_t>(phone)][static_cast<size_t>(hmm_state)].transitions;
        std::optional<float> self_cost;
        std::optional<float> forward_cost;
        for (size_t idx = 0; idx < transitions.size(); ++idx) {
            const int64_t tid = first_tid + static_cast<int64_t>(idx);
            if (tid < 0 || tid >= static_cast<int64_t>(log_probs.size())) {
                throw std::runtime_error("nyra forced aligner transition id out of range");
            }
            const float cost = -log_probs[static_cast<size_t>(tid)];
            if (transitions[idx].first == hmm_state) {
                self_cost = cost;
            } else {
                forward_cost = cost;
            }
        }
        if (!self_cost.has_value() || !forward_cost.has_value()) {
            throw std::runtime_error("nyra forced aligner: unsupported topology for phone " + std::to_string(phone));
        }
        model.transitions.insert_or_assign(transition_key(phone, hmm_state, forward_pdf),
                                           TransitionCosts{*self_cost, *forward_cost});
    }
}

void parse_lexicon(const std::filesystem::path & path, LanguageModel & model) {
    for_each_line(read_file(path), [&](const std::string & line) {
        auto parts = split_ascii_whitespace(line);
        if (parts.size() < 2) {
            return;
        }
        Pronunciation pron(parts.begin() + 1, parts.end());
        model.lexicon[parts[0]].push_back(std::move(pron));
    });
}

void parse_boundary_correction(const std::filesystem::path & language_dir, const Value & meta, LanguageModel & model) {
    const auto path = language_dir / "boundary_correction.json";
    std::optional<Value> correction;
    if (std::filesystem::exists(path)) {
        correction = io::json::parse(read_file(path));
    } else if (const auto * value = meta.find("boundary_correction")) {
        correction = *value;
    }
    if (!correction.has_value() || !correction->is_object() || correction->as_object().empty()) {
        return;
    }
    BoundaryCorrection out;
    if (const auto * v = correction->find("start_after_pause_s")) {
        out.start_after_pause_s = v->as_number();
    }
    if (const auto * v = correction->find("end_before_pause_s")) {
        out.end_before_pause_s = v->as_number();
    }
    if (const auto * v = correction->find("junction_s")) {
        out.junction_s = v->as_number();
    }
    model.boundary_correction = out;
}

// g2p.json names the reference's data file; the staged package holds it as a sorted TSV.
std::string staged_tsv(const Value & config, const char * key) {
    const std::string name = config.require(key).as_string();
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".tsv") != 0) {
        throw std::runtime_error("nyra forced aligner needs " + name +
                                 " staged as a TSV; restage the model with tools/gguf/nyra_forced_aligner_convert.py");
    }
    return name;
}

template <typename T>
std::vector<T> read_typed_tensor(const assets::TensorSource & weights, const std::string & name, ggml_type expected,
                                 size_t columns) {
    const auto raw = weights.require_tensor_data(name);
    if (assets::ggml_type_for_tensor_dtype(raw.metadata.dtype) != expected || raw.bytes.size() % sizeof(T) != 0) {
        throw std::runtime_error("nyra forced aligner tensor " + name + " has dtype " + raw.metadata.dtype +
                                 ", expected " + ggml_type_name(expected));
    }
    std::vector<T> out(raw.bytes.size() / sizeof(T));
    std::memcpy(out.data(), raw.bytes.data(), raw.bytes.size());
    if (columns != 0 && out.size() % columns != 0) {
        throw std::runtime_error("nyra forced aligner tensor " + name + " must have " + std::to_string(columns) +
                                 " columns");
    }
    return out;
}

std::vector<MecabEntry> read_mecab_entries(const assets::TensorSource & weights, const std::string & prefix,
                                           size_t prons) {
    const auto ids = read_typed_tensor<int16_t>(weights, prefix + "_entries", GGML_TYPE_I16, 3);
    const auto features = read_typed_tensor<int32_t>(weights, prefix + "_features", GGML_TYPE_I32, 2);
    if (ids.size() / 3 != features.size() / 2) {
        throw std::runtime_error("nyra forced aligner " + prefix + "_entries and _features differ in length");
    }
    std::vector<MecabEntry> out(ids.size() / 3);
    for (size_t i = 0; i < out.size(); ++i) {
        const int32_t pron = features[2 * i];
        const int32_t pos = features[2 * i + 1];
        if (pron < -1 || pron >= static_cast<int32_t>(prons) || pos < 0 || pos > 2) {
            throw std::runtime_error("nyra forced aligner " + prefix + "_features entry " + std::to_string(i) +
                                     " is out of range");
        }
        out[i] = MecabEntry{ids[3 * i], ids[3 * i + 1], ids[3 * i + 2], pron, static_cast<MecabPos>(pos)};
    }
    return out;
}

// mecab.json + "<code>.mecab_*" tensors: the compiled UniDic-lite dictionary
// as staged by tools/gguf/nyra_forced_aligner_convert.py.
std::shared_ptr<const MecabDictionary> load_mecab(const std::filesystem::path & path, const std::string & code,
                                                  const assets::TensorSource & weights) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("nyra forced aligner Japanese needs the staged MeCab dictionary (" + path.string() +
                                 "); restage the model with tools/gguf/nyra_forced_aligner_convert.py");
    }
    const auto config = io::json::parse(read_file(path));
    auto dic = std::make_shared<MecabDictionary>();
    for (const auto & pron : config.require("prons").as_array()) {
        dic->prons.push_back(pron.as_string());
    }
    dic->left_size = static_cast<int32_t>(config.require("left_size").as_i64());
    dic->right_size = static_cast<int32_t>(config.require("right_size").as_i64());
    if (const auto * grouping = config.find("max_grouping_size")) {
        dic->max_grouping_size = static_cast<int32_t>(grouping->as_i64());
    }
    const std::string prefix = code + ".mecab";
    dic->darts = read_typed_tensor<int32_t>(weights, prefix + "_darts", GGML_TYPE_I32, 2);
    dic->entries = read_mecab_entries(weights, prefix, dic->prons.size());
    dic->unknown = read_mecab_entries(weights, prefix + "_unknown", dic->prons.size());
    dic->matrix = read_typed_tensor<int16_t>(weights, prefix + "_matrix", GGML_TYPE_I16, 0);
    if (dic->left_size <= 0 || dic->right_size <= 0 ||
        dic->matrix.size() != static_cast<size_t>(dic->left_size) * static_cast<size_t>(dic->right_size)) {
        throw std::runtime_error("nyra forced aligner MeCab matrix does not match left_size x right_size");
    }
    const auto char_info = read_typed_tensor<int32_t>(weights, prefix + "_char_info", GGML_TYPE_I32, 0);
    dic->char_info.assign(char_info.begin(), char_info.end());
    for (const auto & category : config.require("categories").as_array()) {
        const auto & unknown = category.require("unknown").as_array();
        MecabCategory out{static_cast<int32_t>(unknown.at(0).as_i64()), static_cast<int32_t>(unknown.at(1).as_i64())};
        if (out.unknown_begin < 0 || out.unknown_count < 0 ||
            static_cast<size_t>(out.unknown_begin) + static_cast<size_t>(out.unknown_count) > dic->unknown.size()) {
            throw std::runtime_error("nyra forced aligner MeCab category " + category.require("name").as_string() +
                                     " names unknown entries out of range");
        }
        dic->categories.push_back(out);
    }
    for (const auto & entry : dic->entries) {
        if (entry.left_id < 0 || entry.right_id < 0 || entry.left_id >= dic->right_size || entry.right_id >= dic->left_size) {
            throw std::runtime_error("nyra forced aligner MeCab entry connection id out of range");
        }
    }
    return dic;
}

void parse_g2p(const std::filesystem::path & language_dir, const Value & meta, const std::string & code,
               const assets::TensorSource & weights, LanguageModel & model) {
    const auto * g2p = meta.find("g2p");
    if (g2p == nullptr || g2p->is_null()) {
        const auto phone_map_path = language_dir / "phone_map.json";
        if (std::filesystem::exists(phone_map_path)) {
            const auto phone_map = io::json::parse(read_file(phone_map_path));
            if (const auto * manual = phone_map.find("manual_prons")) {
                for (const auto & [word, pron] : manual->as_object()) {
                    model.manual_pronunciations.emplace(word, split_phones(pron.as_string()));
                }
            }
        }
        return;
    }
    model.g2p_kind = g2p->require("kind").as_string();
    if (model.g2p_kind == "nordic") {
        const auto config = io::json::parse(read_file(language_dir / "g2p.json"));
        model.nst_lexicon = WordTable::from_tsv(read_file(language_dir / staged_tsv(config, "lexicon")));
    } else if (model.g2p_kind == "german") {
        const auto config = io::json::parse(read_file(language_dir / "g2p.json"));
        model.german.dictionary = WordTable::from_tsv(read_file(language_dir / staged_tsv(config, "dictionary")));
        if (const auto * map = config.find("map")) {
            for (const auto & [phone, target] : map->as_object()) {
                Units units;
                if (target.is_string()) {
                    units.push_back(target.as_string());
                } else {
                    for (const auto & unit : target.as_array()) {
                        units.push_back(unit.as_string());
                    }
                }
                model.german.map.emplace(phone, std::move(units));
            }
        }
        if (const auto * drop = config.find("drop")) {
            for (const auto & phone : drop->as_array()) {
                model.german.drop.insert(phone.as_string());
            }
        }
        if (const auto * collapse = config.find("collapse_repeats")) {
            model.german.collapse_repeats = collapse->as_bool();
        }
    } else if (model.g2p_kind == "japanese") {
        model.mecab = load_mecab(language_dir / "mecab.json", code, weights);
    }
}

}  // namespace

uint64_t transition_key(int64_t phone, int64_t hmm_state, int64_t pdf) {
    return (static_cast<uint64_t>(phone) << 40U) | (static_cast<uint64_t>(hmm_state) << 32U) |
           static_cast<uint64_t>(static_cast<uint32_t>(pdf));
}

int32_t LanguageModel::pdf_for(int32_t left, int32_t center, int32_t right, int32_t pdf_class) const {
    const int64_t index = ((static_cast<int64_t>(left) * table_phones + center) * table_phones + right) * table_classes +
                          pdf_class;
    if (left < 0 || center < 0 || right < 0 || left >= table_phones || center >= table_phones ||
        right >= table_phones || pdf_class < 0 || pdf_class >= table_classes) {
        return -1;
    }
    return pdf_table[static_cast<size_t>(index)];
}

const TransitionCosts & LanguageModel::transition_costs(int32_t phone, int32_t hmm_state, int32_t pdf) const {
    const auto it = transitions.find(transition_key(phone, hmm_state, pdf));
    if (it == transitions.end()) {
        throw std::runtime_error("nyra forced aligner has no transition state for phone " + std::to_string(phone) +
                                 " state " + std::to_string(hmm_state) + " pdf " + std::to_string(pdf));
    }
    return it->second;
}

bool LanguageModel::has_phone(const std::string & phone) const {
    return phone_to_id.find(phone) != phone_to_id.end();
}

std::string normalize_language_code(const std::string & language) {
    std::string out = io::lowercase_ascii(io::trim_ascii_whitespace(language));
    std::replace(out.begin(), out.end(), '_', '-');
    const size_t dash = out.find('-');
    return dash == std::string::npos ? out : out.substr(0, dash);
}

modules::Wav2Vec2EncoderConfig parse_backbone_config(const Value & config) {
    if (config.require("model_type").as_string() != "wav2vec2") {
        throw std::runtime_error("nyra forced aligner backbone must be model_type=wav2vec2");
    }
    modules::Wav2Vec2EncoderConfig out;
    out.hidden_size = config.require("hidden_size").as_i64();
    out.intermediate_size = config.require("intermediate_size").as_i64();
    out.num_hidden_layers = config.require("num_hidden_layers").as_i64();
    out.output_hidden_layer = out.num_hidden_layers;
    out.num_attention_heads = config.require("num_attention_heads").as_i64();
    out.num_conv_pos_embeddings = config.require("num_conv_pos_embeddings").as_i64();
    out.num_conv_pos_embedding_groups = config.require("num_conv_pos_embedding_groups").as_i64();
    out.layer_norm_eps = config.require("layer_norm_eps").as_f32();
    out.conv_dim.clear();
    out.conv_kernel.clear();
    out.conv_stride.clear();
    for (const auto & v : config.require("conv_dim").as_array()) {
        out.conv_dim.push_back(v.as_i64());
    }
    for (const auto & v : config.require("conv_kernel").as_array()) {
        out.conv_kernel.push_back(v.as_i64());
    }
    for (const auto & v : config.require("conv_stride").as_array()) {
        out.conv_stride.push_back(v.as_i64());
    }
    if (out.conv_dim.empty() || out.conv_dim.size() != out.conv_kernel.size() ||
        out.conv_dim.size() != out.conv_stride.size()) {
        throw std::runtime_error("nyra forced aligner backbone conv_dim/conv_kernel/conv_stride must be equally sized");
    }
    int64_t hop = 1;
    int64_t receptive = 1;
    for (size_t i = 0; i < out.conv_kernel.size(); ++i) {
        receptive += (out.conv_kernel[i] - 1) * hop;
        hop *= out.conv_stride[i];
    }
    if (hop != kHopSamples || receptive != kReceptiveField) {
        throw std::runtime_error("nyra forced aligner backbone must have a 320-sample hop and 400-sample receptive field");
    }
    const std::string norm = config.require("feat_extract_norm").as_string();
    if (norm == "layer") {
        out.feature_extractor_norm = modules::Wav2Vec2FeatureExtractorNorm::LayerNormEveryLayer;
    } else if (norm == "group") {
        out.feature_extractor_norm = modules::Wav2Vec2FeatureExtractorNorm::FirstLayerGroupNorm;
    } else {
        throw std::runtime_error("nyra forced aligner backbone feat_extract_norm must be layer or group");
    }
    const bool stable = config.require("do_stable_layer_norm").as_bool();
    out.encoder_layer_norm_order = stable ? modules::Wav2Vec2EncoderLayerNormOrder::PreNorm
                                          : modules::Wav2Vec2EncoderLayerNormOrder::PostNorm;
    out.apply_encoder_input_layer_norm = !stable;
    // The reference replaces the final layer norm by Identity: hidden state
    // max(layers) is the raw output of that transformer layer.
    out.apply_final_layer_norm = false;
    return out;
}

std::shared_ptr<const LanguageModel> load_language_model(
    const std::filesystem::path & language_dir,
    const std::string & code,
    const assets::TensorSource & weights,
    int64_t backbone_hidden_size) {
    auto model = std::make_shared<LanguageModel>();
    const auto meta = io::json::parse(read_file(language_dir / "meta.json"));
    model->language = code;
    if (const auto * variant = meta.find("variant")) {
        model->variant = variant->as_string();
    }
    model->frame_shift = meta.require("frame_shift").as_number();
    model->acoustic_scale = meta.require("acoustic_scale").as_number();
    for (const auto & rung : meta.require("beam_ladder").as_array()) {
        std::vector<double> beams;
        for (const auto & beam : rung.as_array()) {
            beams.push_back(beam.as_number());
        }
        model->beam_ladder.push_back(std::move(beams));
    }

    int64_t max_id = -1;
    for (const auto & [phone, id] : meta.require("phones").as_object()) {
        const int64_t value = id.as_i64();
        if (value < 0 || value >= kMaxPhoneId) {
            throw std::runtime_error("nyra forced aligner phone " + phone + " has id " + std::to_string(value) +
                                     " out of range");
        }
        model->phone_to_id.emplace(phone, static_cast<int32_t>(value));
        max_id = std::max(max_id, value);
    }
    model->id_to_phone.assign(static_cast<size_t>(max_id + 1), "");
    for (const auto & [phone, id] : model->phone_to_id) {
        model->id_to_phone[static_cast<size_t>(id)] = phone;
    }
    const std::string silence = meta.require("silence_phone").as_string();
    if (!model->has_phone(silence)) {
        throw std::runtime_error("nyra forced aligner silence phone " + silence + " is not in the phone table");
    }
    model->silence_id = model->phone_to_id.at(silence);
    parse_topology(meta, *model);

    for (const auto & [tag, unit] : meta.require("sound_tags").as_object()) {
        model->sound_tags.emplace(tag, unit.as_string());
    }
    if (const auto * fillers = meta.find("filler_tags")) {
        for (const auto & tag : fillers->as_array()) {
            model->filler_tags.push_back(io::lowercase_ascii(tag.as_string()));
        }
    } else {
        model->filler_tags = {"[uh]", "[um]"};
    }

    parse_frontend(meta, *model);
    parse_feature_chain(
        meta, code, weights, backbone_hidden_size * static_cast<int64_t>(model->frontend.layers.size()), *model);
    parse_gmm(code, weights, *model);
    if (meta.require("num_pdfs").as_i64() != model->num_pdfs) {
        throw std::runtime_error("nyra forced aligner num_pdfs does not match pdf_offsets");
    }
    parse_transition_model(code, weights, *model);
    parse_lexicon(language_dir / "lexicon.txt", *model);
    parse_boundary_correction(language_dir, meta, *model);
    parse_g2p(language_dir, meta, code, weights, *model);
    return model;
}

std::shared_ptr<const NyraForcedAlignerAssets> load_nyra_forced_aligner_assets(const std::filesystem::path & model_root) {
    auto assets = std::make_shared<NyraForcedAlignerAssets>();
    assets->resources = engine::model_spec::load_resource_bundle(
        model_root,
        engine::model_spec::default_spec_path("nyra_forced_aligner"));
    assets->backbone_config = parse_backbone_config(assets->resources.parse_json("backbone_config"));
    const auto manifest = assets->resources.parse_json("manifest");
    for (const auto & [code, entry] : manifest.require("languages").as_object()) {
        LanguageEntry language;
        language.code = code;
        language.path = entry.require("path").as_string();
        const std::filesystem::path relative(language.path);
        if (relative.empty() || relative.is_absolute() || relative.has_root_name() ||
            std::any_of(relative.begin(), relative.end(), [](const auto & part) { return part == ".."; })) {
            throw std::runtime_error("nyra forced aligner language " + code + " path must stay inside the package");
        }
        if (const auto * name = entry.find("name")) {
            language.name = name->as_string();
        }
        language.status = "ok";
        if (const auto * status = entry.find("status")) {
            language.status = status->as_string();
        }
        assets->languages.emplace(code, std::move(language));
    }
    if (assets->languages.empty()) {
        throw std::runtime_error("nyra forced aligner languages.json lists no languages");
    }
    assets->backbone_weights = assets->resources.open_tensor_source("backbone");
    assets->language_weights = assets->resources.open_tensor_source("languages");
    return assets;
}

std::shared_ptr<const LanguageModel> load_language_model(
    const NyraForcedAlignerAssets & assets,
    const std::string & language) {
    const std::string code = normalize_language_code(language);
    const auto it = assets.languages.find(code);
    if (it == assets.languages.end()) {
        std::string available;
        for (const auto & [name, _] : assets.languages) {
            available += (available.empty() ? "" : ", ") + name;
        }
        throw std::runtime_error("nyra forced aligner has no model for language '" + language + "'; available: " + available);
    }
    const auto language_dir = assets.resources.model_root() / it->second.path;
    return load_language_model(language_dir, code, *assets.language_weights, assets.backbone_config.hidden_size);
}

}  // namespace engine::community_models::nyra_forced_aligner
