#include "engine/community_models/nyra_forced_aligner/alignment.h"

#include "parallel.h"

#include "engine/framework/io/text.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace engine::community_models::nyra_forced_aligner {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr double kConfidenceScale = 10.0;
constexpr double kJoinEpsilon = 1.0e-3;

struct LatticeArc {
    int32_t src = 0;
    int32_t dst = 0;
    int32_t phone = 0;
    int32_t token = 0;
};

// Expanded lattice node: (node after the pending arc, left phone, pending arc).
using ExpandKey = std::array<int32_t, 3>;

struct ExpandKeyHash {
    size_t operator()(const ExpandKey & key) const noexcept {
        uint64_t h = static_cast<uint32_t>(key[0]);
        h = h * 0x9E3779B97F4A7C15ULL ^ static_cast<uint32_t>(key[1]);
        h = h * 0x9E3779B97F4A7C15ULL ^ static_cast<uint32_t>(key[2]);
        return static_cast<size_t>(h ^ (h >> 29U));
    }
};

struct Instance {
    int32_t left = 0;
    int32_t center = 0;
    int32_t right = 0;
    int32_t token = 0;
};

// Lattice phone of an estimated word: expands to a loop over the speech
// phones and acts as silence in its neighbours' triphone context.
constexpr int32_t kEstimatedPhone = -2;

struct Port {
    int32_t state = 0;
    float cost = 0.0F;
};

struct ChainState {
    int32_t pdf = 0;
    TransitionCosts costs;
};

struct LoopPhone {
    int32_t phone = 0;
    std::vector<ChainState> states;
};

// Every phone with an HMM except silence and sound-event units, in silence
// context; phones without a pdf there are left out.
std::vector<LoopPhone> speech_loop(const LanguageModel & model) {
    std::unordered_set<std::string> sound_units;
    for (const auto & [tag, unit] : model.sound_tags) {
        sound_units.insert(unit);
    }
    std::vector<LoopPhone> out;
    for (size_t p = 1; p < model.topology.size(); ++p) {
        const auto phone = static_cast<int32_t>(p);
        if (phone == model.silence_id || model.topology[p].empty() || sound_units.count(model.id_to_phone[p]) != 0) {
            continue;
        }
        LoopPhone loop{phone, {}};
        for (size_t s = 0; s < model.topology[p].size(); ++s) {
            const int32_t pdf =
                model.pdf_for(model.silence_id, phone, model.silence_id, model.topology[p][s].pdf_class);
            if (pdf < 0) {
                loop.states.clear();
                break;
            }
            loop.states.push_back({pdf, model.transition_costs(phone, static_cast<int32_t>(s), pdf)});
        }
        if (!loop.states.empty()) {
            out.push_back(std::move(loop));
        }
    }
    if (out.empty()) {
        throw std::runtime_error("nyra forced aligner: the model has no speech phones to estimate words with");
    }
    return out;
}

double round6(double value) {
    return round_decimal(value, 6);
}

std::string word_type(const std::string & word, const std::string & phone, const LanguageModel & model) {
    const std::string low = io::lowercase_ascii(word);
    if (std::find(model.filler_tags.begin(), model.filler_tags.end(), low) != model.filler_tags.end()) {
        return "f";
    }
    if (!word.empty() && word.front() == '[' && word.back() == ']') {
        for (const auto & [tag, unit] : model.sound_tags) {
            if (unit == phone) {
                return "s";
            }
        }
    }
    if (!word.empty() && word.back() == '*') {
        return "c";
    }
    return "w";
}

void fit_phones(AlignedWord & word) {
    auto & phones = word.phones;
    if (phones.empty()) {
        return;
    }
    phones.front().start = word.start;
    phones.back().end = word.end;
    double t = word.start;
    for (auto & phone : phones) {
        phone.start = std::min(std::max(phone.start, t), word.end);
        phone.end = std::min(std::max(phone.end, phone.start), word.end);
        t = phone.end;
    }
    phones.back().end = word.end;
}

}  // namespace

DecodeGraph build_decode_graph(const std::vector<Token> & tokens, const LanguageModel & model) {
    // ---- phone lattice ----
    std::vector<LatticeArc> arcs;
    std::vector<std::vector<int32_t>> arcs_from;
    const auto new_node = [&]() {
        arcs_from.emplace_back();
        return static_cast<int32_t>(arcs_from.size() - 1);
    };
    const auto add_arc = [&](int32_t src, int32_t dst, int32_t phone, int32_t token) {
        arcs.push_back({src, dst, phone, token});
        arcs_from[static_cast<size_t>(src)].push_back(static_cast<int32_t>(arcs.size() - 1));
    };
    std::vector<int32_t> junctions{new_node()};
    for (const auto & token : tokens) {
        const int32_t next = new_node();
        if (token.estimated) {
            add_arc(junctions.back(), next, kEstimatedPhone, token.index);
        }
        for (const auto & pron : token.prons) {
            int32_t cur = junctions.back();
            for (size_t k = 0; k < pron.size(); ++k) {
                const auto phone = model.phone_to_id.find(pron[k]);
                if (phone == model.phone_to_id.end()) {
                    throw std::runtime_error("nyra forced aligner pronunciation of '" + token.word +
                                             "' uses unknown phone '" + pron[k] + "'");
                }
                const int32_t dst = k + 1 == pron.size() ? next : new_node();
                add_arc(cur, dst, phone->second, token.index);
                cur = dst;
            }
        }
        junctions.push_back(next);
    }
    for (const int32_t junction : junctions) {
        add_arc(junction, junction, model.silence_id, -1);
    }
    const int32_t start_node = junctions.front();
    const int32_t end_node = junctions.back();

    // ---- delayed triphone expansion ----
    std::vector<Instance> instances;
    const auto new_instance = [&](int32_t left, int32_t center, int32_t right, int32_t token) {
        instances.push_back({left, center, right, token});
        return static_cast<int32_t>(instances.size() - 1);
    };
    std::vector<ExpandKey> expanded_keys;
    std::unordered_map<ExpandKey, size_t, ExpandKeyHash> expanded_index;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> expanded_out;  // (arc, instance)
    std::unordered_map<ExpandKey, int32_t, ExpandKeyHash> flush_of;
    std::unordered_set<ExpandKey, ExpandKeyHash> seen;
    std::vector<ExpandKey> stack;
    std::vector<std::pair<ExpandKey, int32_t>> init_keys;
    for (const int32_t aid : arcs_from[static_cast<size_t>(start_node)]) {
        const ExpandKey key{arcs[static_cast<size_t>(aid)].dst, 0, aid};
        init_keys.emplace_back(key, aid);
        if (seen.insert(key).second) {
            stack.push_back(key);
        }
    }
    while (!stack.empty()) {
        const ExpandKey key = stack.back();
        stack.pop_back();
        const auto & pending = arcs[static_cast<size_t>(key[2])];
        std::vector<std::pair<int32_t, int32_t>> out;
        for (const int32_t bid : arcs_from[static_cast<size_t>(key[0])]) {
            const auto & next_arc = arcs[static_cast<size_t>(bid)];
            out.emplace_back(bid, new_instance(key[1], pending.phone, next_arc.phone, pending.token));
            const ExpandKey next_key{next_arc.dst, pending.phone, bid};
            if (seen.insert(next_key).second) {
                stack.push_back(next_key);
            }
        }
        expanded_index.emplace(key, expanded_keys.size());
        expanded_keys.push_back(key);
        expanded_out.push_back(std::move(out));
        if (key[0] == end_node) {
            flush_of.emplace(key, new_instance(key[1], pending.phone, 0, pending.token));
        }
    }
    std::vector<std::pair<int32_t, int32_t>> instance_arcs;
    std::vector<int32_t> instance_start;
    std::vector<int32_t> instance_final;
    for (size_t e = 0; e < expanded_keys.size(); ++e) {
        const ExpandKey & key = expanded_keys[e];
        const int32_t c_phone = arcs[static_cast<size_t>(key[2])].phone;
        for (const auto & [bid, iid] : expanded_out[e]) {
            const ExpandKey next_key{arcs[static_cast<size_t>(bid)].dst, c_phone, bid};
            if (const auto it = expanded_index.find(next_key); it != expanded_index.end()) {
                for (const auto & next : expanded_out[it->second]) {
                    instance_arcs.emplace_back(iid, next.second);
                }
            }
            if (const auto it = flush_of.find(next_key); it != flush_of.end()) {
                instance_arcs.emplace_back(iid, it->second);
            }
        }
        if (const auto it = flush_of.find(key); it != flush_of.end()) {
            instance_final.push_back(it->second);
        }
    }
    for (const auto & [key, aid] : init_keys) {
        (void)aid;
        if (const auto it = expanded_index.find(key); it != expanded_index.end()) {
            for (const auto & next : expanded_out[it->second]) {
                instance_start.push_back(next.second);
            }
        }
        if (const auto it = flush_of.find(key); it != flush_of.end()) {
            instance_start.push_back(it->second);
        }
    }
    if (instances.empty()) {
        throw std::runtime_error("nyra forced aligner: empty decode graph (no alignable tokens)");
    }

    // ---- expand instances to HMM states ----
    // A phone instance is one chain of states, entered at its first state and
    // left from its last; an estimated word's instance is a loop of chains,
    // one per speech phone, each entry paying a uniform phone penalty.
    DecodeGraph graph;
    std::vector<std::vector<Port>> entries(instances.size());
    std::vector<std::vector<Port>> exits(instances.size());
    std::vector<LoopPhone> loop;
    float loop_penalty = 0.0F;
    const auto context = [&](int32_t phone) { return phone == kEstimatedPhone ? model.silence_id : phone; };
    const auto add_arc_state = [&](int32_t src, int32_t dst, float cost) {
        graph.arc_src.push_back(src);
        graph.arc_dst.push_back(dst);
        graph.arc_cost.push_back(cost);
    };
    // Appends one phone's chain; returns its exit port.
    const auto add_chain = [&](int32_t phone, const std::vector<ChainState> & chain, int32_t token, int32_t iid) {
        const int32_t base = static_cast<int32_t>(graph.pdf.size());
        float previous_forward = 0.0F;
        for (size_t s = 0; s < chain.size(); ++s) {
            graph.pdf.push_back(chain[s].pdf);
            graph.self_cost.push_back(chain[s].costs.self_cost);
            graph.state_token.push_back(token);
            graph.state_phone.push_back(phone);
            graph.state_instance.push_back(iid);
            if (s > 0) {
                add_arc_state(base + static_cast<int32_t>(s) - 1, base + static_cast<int32_t>(s), previous_forward);
            }
            previous_forward = chain[s].costs.forward_cost;
        }
        return Port{base + static_cast<int32_t>(chain.size()) - 1, previous_forward};
    };
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto & inst = instances[i];
        const auto iid = static_cast<int32_t>(i);
        if (inst.center == kEstimatedPhone) {
            if (loop.empty()) {
                loop = speech_loop(model);
                loop_penalty = static_cast<float>(std::log(static_cast<double>(loop.size())));
            }
            for (const auto & phone : loop) {
                entries[i].push_back({static_cast<int32_t>(graph.pdf.size()), loop_penalty});
                exits[i].push_back(add_chain(phone.phone, phone.states, inst.token, iid));
            }
            for (const auto & from : exits[i]) {
                for (const auto & to : entries[i]) {
                    add_arc_state(from.state, to.state, from.cost + to.cost);
                }
            }
            continue;
        }
        const auto & states = model.topology[static_cast<size_t>(inst.center)];
        if (states.empty()) {
            throw std::runtime_error("nyra forced aligner has no topology for phone " + std::to_string(inst.center));
        }
        const int32_t left = context(inst.left);
        const int32_t right = context(inst.right);
        std::vector<ChainState> chain;
        for (size_t s = 0; s < states.size(); ++s) {
            const int32_t pdf = model.pdf_for(left, inst.center, right, states[s].pdf_class);
            if (pdf < 0) {
                throw std::runtime_error("nyra forced aligner: no pdf for context (" + std::to_string(left) + "," +
                                         std::to_string(inst.center) + "," + std::to_string(right) + ")");
            }
            chain.push_back({pdf, model.transition_costs(inst.center, static_cast<int32_t>(s), pdf)});
        }
        entries[i].push_back({static_cast<int32_t>(graph.pdf.size()), 0.0F});
        exits[i].push_back(add_chain(inst.center, chain, inst.token, iid));
    }
    for (const auto & [a, b] : instance_arcs) {
        for (const auto & from : exits[static_cast<size_t>(a)]) {
            for (const auto & to : entries[static_cast<size_t>(b)]) {
                add_arc_state(from.state, to.state, from.cost + to.cost);
            }
        }
    }
    for (const int32_t iid : instance_start) {
        for (const auto & entry : entries[static_cast<size_t>(iid)]) {
            graph.start_states.push_back(entry.state);
        }
    }
    std::sort(graph.start_states.begin(), graph.start_states.end());
    graph.start_states.erase(std::unique(graph.start_states.begin(), graph.start_states.end()), graph.start_states.end());
    std::sort(instance_final.begin(), instance_final.end());
    instance_final.erase(std::unique(instance_final.begin(), instance_final.end()), instance_final.end());
    for (const int32_t iid : instance_final) {
        for (const auto & exit : exits[static_cast<size_t>(iid)]) {
            graph.final_states.push_back(exit.state);
            graph.final_costs.push_back(exit.cost);
        }
    }
    graph.unique_pdfs = graph.pdf;
    std::sort(graph.unique_pdfs.begin(), graph.unique_pdfs.end());
    graph.unique_pdfs.erase(std::unique(graph.unique_pdfs.begin(), graph.unique_pdfs.end()), graph.unique_pdfs.end());
    graph.pdf_compact.reserve(graph.pdf.size());
    for (const int32_t pdf : graph.pdf) {
        graph.pdf_compact.push_back(static_cast<int32_t>(
            std::lower_bound(graph.unique_pdfs.begin(), graph.unique_pdfs.end(), pdf) - graph.unique_pdfs.begin()));
    }
    return graph;
}

double pdf_loglike(const LanguageModel & model, const float * frame, int32_t pdf) {
    const int64_t begin = model.pdf_offsets[static_cast<size_t>(pdf)];
    const int64_t end = model.pdf_offsets[static_cast<size_t>(pdf) + 1];
    const int64_t dim = model.dim;
    double best = -std::numeric_limits<double>::infinity();
    thread_local std::vector<double> scores;
    scores.resize(static_cast<size_t>(end - begin));
    for (int64_t g = begin; g < end; ++g) {
        const float * miv = model.means_invvars.data() + g * dim;
        const float * nhiv = model.neg_half_inv_vars.data() + g * dim;
        double s = model.gconsts[static_cast<size_t>(g)];
        for (int64_t d = 0; d < dim; ++d) {
            const double x = frame[d];
            s += x * miv[d] + x * x * nhiv[d];
        }
        scores[static_cast<size_t>(g - begin)] = s;
        best = std::max(best, s);
    }
    double total = 0.0;
    for (int64_t g = begin; g < end; ++g) {
        total += std::exp(scores[static_cast<size_t>(g - begin)] - best);
    }
    return best + std::log(total);
}

EmissionCosts compute_emission_costs(
    const LanguageModel & model,
    const std::vector<float> & features,
    int64_t frames,
    const std::vector<int32_t> & unique_pdfs,
    int threads) {
    EmissionCosts out;
    out.frames = frames;
    out.pdfs = static_cast<int64_t>(unique_pdfs.size());
    out.costs.resize(static_cast<size_t>(frames * out.pdfs));
    out.best_loglike.resize(static_cast<size_t>(frames));
    const float scale = static_cast<float>(-model.acoustic_scale);
    const int64_t dim = model.dim;
    parallel_ranges(frames, 32, threads, [&](int64_t begin, int64_t end) {
        std::vector<double> loglike(static_cast<size_t>(model.num_pdfs));
        for (int64_t t = begin; t < end; ++t) {
            const float * frame = features.data() + t * dim;
            double best = -std::numeric_limits<double>::infinity();
            for (int64_t p = 0; p < model.num_pdfs; ++p) {
                loglike[static_cast<size_t>(p)] = pdf_loglike(model, frame, static_cast<int32_t>(p));
                best = std::max(best, loglike[static_cast<size_t>(p)]);
            }
            out.best_loglike[static_cast<size_t>(t)] = static_cast<float>(best);
            float * row = out.costs.data() + t * out.pdfs;
            for (int64_t u = 0; u < out.pdfs; ++u) {
                row[u] = scale * static_cast<float>(loglike[static_cast<size_t>(unique_pdfs[static_cast<size_t>(u)])]);
            }
        }
    });
    return out;
}

std::optional<std::vector<int32_t>> viterbi_decode(const DecodeGraph & graph, const EmissionCosts & emissions, double beam) {
    const int64_t frames = emissions.frames;
    const int64_t num_states = static_cast<int64_t>(graph.pdf.size());
    if (frames <= 0) {
        return std::nullopt;
    }
    // Arcs grouped by source, stable in arc order.
    std::vector<int64_t> arc_start(static_cast<size_t>(num_states + 1), 0);
    for (const int32_t src : graph.arc_src) {
        ++arc_start[static_cast<size_t>(src) + 1];
    }
    std::partial_sum(arc_start.begin(), arc_start.end(), arc_start.begin());
    std::vector<int32_t> a_dst(graph.arc_dst.size());
    std::vector<float> a_cost(graph.arc_cost.size());
    {
        std::vector<int64_t> fill(arc_start.begin(), arc_start.end() - 1);
        for (size_t k = 0; k < graph.arc_src.size(); ++k) {
            const int64_t slot = fill[static_cast<size_t>(graph.arc_src[k])]++;
            a_dst[static_cast<size_t>(slot)] = graph.arc_dst[k];
            a_cost[static_cast<size_t>(slot)] = graph.arc_cost[k];
        }
    }
    std::vector<float> final_cost(static_cast<size_t>(num_states), kInf);
    for (size_t i = 0; i < graph.final_states.size(); ++i) {
        final_cost[static_cast<size_t>(graph.final_states[i])] = graph.final_costs[i];
    }
    const float * E = emissions.costs.data();
    const int64_t P = emissions.pdfs;
    const int32_t * pdfc = graph.pdf_compact.data();

    std::vector<int64_t> last_seen(static_cast<size_t>(num_states), -1);
    std::vector<float> scratch(static_cast<size_t>(num_states));
    std::vector<int64_t> slot(static_cast<size_t>(num_states));
    std::vector<int32_t> active;
    std::vector<float> cost_active;
    std::vector<int32_t> frame_dst(static_cast<size_t>(num_states));
    std::vector<int32_t> frame_src(static_cast<size_t>(num_states));
    std::vector<float> cost_buffer(static_cast<size_t>(num_states));
    active.reserve(static_cast<size_t>(num_states));
    cost_active.reserve(static_cast<size_t>(num_states));
    for (const int32_t s : graph.start_states) {
        active.push_back(s);
        cost_active.push_back(E[pdfc[s]]);
    }
    std::vector<int32_t> back_dst;
    std::vector<int32_t> back_src;
    back_dst.reserve(static_cast<size_t>(1024 + frames * 8));
    back_src.reserve(static_cast<size_t>(1024 + frames * 8));
    std::vector<int64_t> offsets(static_cast<size_t>(frames + 1), 0);

    for (int64_t t = 1; t < frames; ++t) {
        int64_t fresh = 0;
        const auto visit = [&](int32_t dst, int32_t src, float score) {
            if (last_seen[static_cast<size_t>(dst)] != t) {
                last_seen[static_cast<size_t>(dst)] = t;
                slot[static_cast<size_t>(dst)] = fresh;
                frame_dst[static_cast<size_t>(fresh)] = dst;
                frame_src[static_cast<size_t>(fresh)] = src;
                scratch[static_cast<size_t>(dst)] = score;
                ++fresh;
            } else if (score < scratch[static_cast<size_t>(dst)]) {
                scratch[static_cast<size_t>(dst)] = score;
                frame_src[static_cast<size_t>(slot[static_cast<size_t>(dst)])] = src;
            }
        };
        for (size_t i = 0; i < active.size(); ++i) {
            const int32_t src = active[i];
            const float c0 = cost_active[i];
            visit(src, src, c0 + graph.self_cost[static_cast<size_t>(src)]);
            for (int64_t k = arc_start[static_cast<size_t>(src)]; k < arc_start[static_cast<size_t>(src) + 1]; ++k) {
                visit(a_dst[static_cast<size_t>(k)], src, c0 + a_cost[static_cast<size_t>(k)]);
            }
        }
        float best = kInf;
        const float * row = E + t * P;
        for (int64_t i = 0; i < fresh; ++i) {
            const int32_t d = frame_dst[static_cast<size_t>(i)];
            const float c = scratch[static_cast<size_t>(d)] + row[pdfc[d]];
            cost_buffer[static_cast<size_t>(i)] = c;
            if (c < best) {
                best = c;
            }
        }
        if (best == kInf) {
            return std::nullopt;
        }
        const double threshold = static_cast<double>(best) + beam;
        active.clear();
        cost_active.clear();
        for (int64_t i = 0; i < fresh; ++i) {
            back_dst.push_back(frame_dst[static_cast<size_t>(i)]);
            back_src.push_back(frame_src[static_cast<size_t>(i)]);
            if (static_cast<double>(cost_buffer[static_cast<size_t>(i)]) <= threshold) {
                active.push_back(frame_dst[static_cast<size_t>(i)]);
                cost_active.push_back(cost_buffer[static_cast<size_t>(i)]);
            }
        }
        offsets[static_cast<size_t>(t + 1)] = static_cast<int64_t>(back_dst.size());
        if (active.empty()) {
            return std::nullopt;
        }
    }

    float best_total = kInf;
    int32_t best_state = -1;
    for (size_t i = 0; i < active.size(); ++i) {
        const float total = cost_active[i] + final_cost[static_cast<size_t>(active[i])];
        if (total < best_total) {
            best_total = total;
            best_state = active[i];
        }
    }
    if (best_state < 0) {
        return std::nullopt;
    }
    std::vector<int32_t> path(static_cast<size_t>(frames));
    int32_t cur = best_state;
    path[static_cast<size_t>(frames - 1)] = cur;
    for (int64_t t = frames - 1; t > 0; --t) {
        int32_t found = -1;
        for (int64_t k = offsets[static_cast<size_t>(t)]; k < offsets[static_cast<size_t>(t + 1)]; ++k) {
            if (back_dst[static_cast<size_t>(k)] == cur) {
                found = back_src[static_cast<size_t>(k)];
                break;
            }
        }
        if (found < 0) {
            throw std::runtime_error("nyra forced aligner Viterbi traceback broken at frame " + std::to_string(t));
        }
        cur = found;
        path[static_cast<size_t>(t - 1)] = cur;
    }
    return path;
}

std::optional<std::vector<int32_t>> decode_with_beam_ladder(
    const DecodeGraph & graph,
    const EmissionCosts & emissions,
    const std::vector<std::vector<double>> & ladder,
    std::vector<BeamAttempt> * attempts) {
    double failed = 0.0;
    for (const auto & rung : ladder) {
        for (const double beam : rung) {
            if (beam <= failed) {
                continue;
            }
            auto path = viterbi_decode(graph, emissions, beam);
            if (attempts != nullptr) {
                attempts->push_back({beam, path.has_value()});
            }
            if (path.has_value()) {
                return path;
            }
            failed = beam;
        }
    }
    return std::nullopt;
}

Alignment build_alignment(
    const DecodeGraph & graph,
    const std::vector<int32_t> & path,
    const std::vector<Token> & tokens,
    const LanguageModel & model,
    const std::vector<float> & features,
    const EmissionCosts & emissions) {
    Alignment out;
    const int64_t frames = static_cast<int64_t>(path.size());
    out.duration = static_cast<double>(frames) * model.frame_shift;
    std::vector<std::pair<int64_t, int64_t>> spans;
    int32_t current_token = std::numeric_limits<int32_t>::min();
    int64_t f0 = 0;
    for (int64_t t = 1; t <= frames; ++t) {
        if (t < frames && graph.state_instance[static_cast<size_t>(path[static_cast<size_t>(t)])] ==
                              graph.state_instance[static_cast<size_t>(path[static_cast<size_t>(t - 1)])]) {
            continue;
        }
        const int32_t state = path[static_cast<size_t>(f0)];
        const int32_t token = graph.state_token[static_cast<size_t>(state)];
        const std::string & phone = model.id_to_phone[static_cast<size_t>(graph.state_phone[static_cast<size_t>(state)])];
        const double start = static_cast<double>(f0) * model.frame_shift;
        const double end = static_cast<double>(t) * model.frame_shift;
        if (token < 0) {
            out.silences.push_back({phone, start, end});
        } else {
            if (out.words.empty() || current_token != token) {
                const auto & tok = tokens[static_cast<size_t>(token)];
                AlignedWord word;
                word.word = tok.original;
                word.start = start;
                word.end = end;
                word.type = word_type(tok.word, phone, model);
                word.estimated = tok.estimated;
                out.words.push_back(std::move(word));
                spans.emplace_back(f0, t);
                current_token = token;
            }
            if (!out.words.back().estimated) {
                out.words.back().phones.push_back({phone, start, end});
            }
            out.words.back().end = end;
            spans.back().second = t;
        }
        f0 = t;
    }
    for (size_t w = 0; w < out.words.size(); ++w) {
        const auto [begin, end] = spans[w];
        if (end <= begin || out.words[w].estimated) {
            out.words[w].confidence = 0.0;
            continue;
        }
        double gap = 0.0;
        for (int64_t t = begin; t < end; ++t) {
            const int32_t pdf = graph.pdf[static_cast<size_t>(path[static_cast<size_t>(t)])];
            const float forced = static_cast<float>(pdf_loglike(model, features.data() + t * model.dim, pdf));
            gap += std::max(emissions.best_loglike[static_cast<size_t>(t)] - forced, 0.0F);
        }
        out.words[w].confidence = std::exp(-(gap / static_cast<double>(end - begin)) / kConfidenceScale);
    }
    return out;
}

void apply_boundary_correction(Alignment & alignment, const BoundaryCorrection & correction) {
    auto & words = alignment.words;
    if (words.empty()) {
        return;
    }
    const double ds = correction.start_after_pause_s;
    const double de = correction.end_before_pause_s;
    const double dj = correction.junction_s;
    const size_t n = words.size();
    std::vector<std::pair<double, double>> old(n);
    for (size_t i = 0; i < n; ++i) {
        old[i] = {words[i].start, words[i].end};
    }
    auto updated = old;
    for (size_t i = 0; i < n; ++i) {
        const auto [s, e] = old[i];
        const bool joined_before = i > 0 && std::abs(s - old[i - 1].second) < kJoinEpsilon;
        const bool joined_after = i + 1 < n && std::abs(old[i + 1].first - e) < kJoinEpsilon;
        if (!joined_before) {
            const double lo = i > 0 ? (old[i - 1].second + s) / 2.0 : 0.0;
            updated[i].first = std::min(std::max({s - ds, lo, 0.0}), e);
        }
        if (!joined_after) {
            const double hi = i + 1 < n ? (e + old[i + 1].first) / 2.0 : alignment.duration;
            updated[i].second = std::max(std::min(e - de, hi), updated[i].first);
        } else if (dj != 0.0) {
            const double lo = (s + e) / 2.0;
            const double hi = (old[i + 1].first + old[i + 1].second) / 2.0;
            updated[i].second = updated[i + 1].first = std::min(std::max(e - dj, lo), hi);
        }
    }
    std::unordered_map<double, double> start_map;
    std::unordered_map<double, double> end_map;
    for (size_t i = 0; i < n; ++i) {
        const auto [s, e] = updated[i];
        words[i].start = round6(s);
        words[i].end = round6(std::max(e, s));
        start_map[round6(old[i].first)] = words[i].start;
        end_map[round6(old[i].second)] = words[i].end;
        fit_phones(words[i]);
    }
    std::vector<AlignedPhone> kept;
    for (auto & silence : alignment.silences) {
        if (const auto it = end_map.find(round6(silence.start)); it != end_map.end()) {
            silence.start = it->second;
        }
        if (const auto it = start_map.find(round6(silence.end)); it != start_map.end()) {
            silence.end = it->second;
        }
        if (silence.end > silence.start) {
            kept.push_back(silence);
        }
    }
    alignment.silences = std::move(kept);
}

double round_decimal(double value, int digits) {
    if (digits < 0 || digits > 22) {
        throw std::runtime_error("nyra forced aligner: unsupported rounding precision");
    }
    if (!std::isfinite(value)) {
        return value;
    }
    char buffer[400];
    const auto printed = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed, digits);
    if (printed.ec != std::errc()) {
        throw std::runtime_error("nyra forced aligner: cannot round a timestamp");
    }
    // Read the printed decimal back as an integer over 10^digits. Both are exact doubles (below 2^53 and 10^22), so one
    // IEEE division gives the double nearest the decimal, as std::from_chars would. Apple's libc++ has no
    // std::from_chars for double, and std::strtod depends on the locale's decimal point.
    constexpr std::uint64_t kExactLimit = std::uint64_t{1} << 53;
    bool negative = false;
    std::uint64_t mantissa = 0;
    for (const char * c = buffer; c != printed.ptr; ++c) {
        if (*c == '-') {
            negative = true;
        } else if (*c != '.') {
            mantissa = mantissa * 10 + static_cast<std::uint64_t>(*c - '0');
            if (mantissa > kExactLimit) {
                throw std::runtime_error("nyra forced aligner: timestamp too large to round");
            }
        }
    }
    double scale = 1.0;
    for (int i = 0; i < digits; ++i) {
        scale *= 10.0;
    }
    const double out = static_cast<double>(mantissa) / scale;
    return negative ? -out : out;
}

}  // namespace engine::community_models::nyra_forced_aligner
