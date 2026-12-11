#include "engine/models/crisperwhisper/model.h"
#include "engine/community_models/nyra_forced_aligner/text.h"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>

namespace engine::models::crisperwhisper {
namespace {

namespace nfa = engine::community_models::nyra_forced_aligner;

// Length of the UTF-8 whitespace sequence at `i` (the aligner's split: ASCII controls, NEL, Unicode Zs/Zl/Zp), or 0.
size_t whitespace_length(const std::string & text, size_t i) {
    const auto byte = [&](size_t k) { return k < text.size() ? static_cast<unsigned char>(text[k]) : 0u; };
    const unsigned char c = byte(i);
    if ((c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20)) {
        return 1;
    }
    if (c == 0xC2 && (byte(i + 1) == 0x85 || byte(i + 1) == 0xA0)) {
        return 2;
    }
    if (c == 0xE1 && byte(i + 1) == 0x9A && byte(i + 2) == 0x80) {
        return 3;  // U+1680
    }
    if (c == 0xE2 && byte(i + 1) == 0x80 &&
        ((byte(i + 2) >= 0x80 && byte(i + 2) <= 0x8A) || byte(i + 2) == 0xA8 || byte(i + 2) == 0xA9 ||
         byte(i + 2) == 0xAF)) {
        return 3;  // U+2000..200A, U+2028, U+2029, U+202F
    }
    if (c == 0xE2 && byte(i + 1) == 0x81 && byte(i + 2) == 0x9F) {
        return 3;  // U+205F
    }
    if (c == 0xE3 && byte(i + 1) == 0x80 && byte(i + 2) == 0x80) {
        return 3;  // U+3000
    }
    return 0;
}

std::vector<std::string> split_pieces(const std::string & text) {
    std::vector<std::string> out;
    std::string piece;
    for (size_t i = 0; i < text.size();) {
        if (const size_t n = whitespace_length(text, i)) {
            if (!piece.empty()) {
                out.push_back(std::move(piece));
                piece.clear();
            }
            i += n;
        } else {
            piece += text[i++];
        }
    }
    if (!piece.empty()) {
        out.push_back(std::move(piece));
    }
    return out;
}

// Keep the words without aligner output inside the gap between their neighbours, so the timeline runs forward
// without moving an aligned word.
void place_unaligned(std::vector<CrisperWhisperTimedWord> & out) {
    for (size_t i = 0; i < out.size(); ++i) {
        auto & word = out[i];
        if (word.forced) {
            continue;
        }
        const double lo = i > 0 ? out[i - 1].end : 0.0;
        std::optional<double> hi;
        for (size_t j = i + 1; j < out.size(); ++j) {
            if (out[j].forced) {
                hi = out[j].start;
                break;
            }
        }
        double start = word.start < 0 ? lo : std::max(word.start, lo);
        double end = word.start < 0 ? lo : std::max(word.end, lo);
        if (hi && *hi >= lo) {
            start = std::min(start, *hi);
            end = std::min(end, *hi);
        }
        word.start = start;
        word.end = end;
    }
}

// The pause after words[after], between two words with attention timings.
struct Pause {
    size_t after = 0;
    double from = 0.0, to = 0.0, middle = 0.0;
};

std::vector<Pause> attention_pauses(const std::vector<CrisperWhisperWord> & words) {
    std::vector<Pause> out;
    for (size_t k = 0; k + 1 < words.size(); ++k) {
        if (words[k].start >= 0 && words[k + 1].start >= 0) {
            out.push_back({k, words[k].end, words[k + 1].start, (words[k].end + words[k + 1].start) / 2});
        }
    }
    return out;
}

}  // namespace

std::vector<CrisperWhisperTimedWord> retime_words(const std::vector<CrisperWhisperWord> & words,
    const std::vector<CrisperWhisperAlignedPiece> & aligned, bool words_inside_pieces) {
    std::vector<std::string> pieces;
    std::vector<size_t> owner;
    for (size_t i = 0; i < words.size(); ++i) {
        for (auto & piece : split_pieces(words[i].text)) {
            pieces.push_back(std::move(piece));
            owner.push_back(i);
        }
    }
    // The aligner drops a piece only for its spelling, so a dropped piece never equals an aligned one and an
    // in-order match maps every aligned piece back to its word. Japanese pieces come back as MeCab words of the
    // piece's normalised key (lower case, edge punctuation dropped, a cut-off ending in '*'), found in order inside
    // the pieces' keys.
    if (words_inside_pieces) {
        for (auto & piece : pieces) {
            piece = nfa::word_key(piece).value_or(piece);
        }
    }
    std::map<size_t, std::vector<const CrisperWhisperAlignedPiece *>> parts;
    size_t p = 0;
    size_t offset = 0;  // bytes of pieces[p] already matched (words_inside_pieces)
    for (const auto & piece : aligned) {
        if (!words_inside_pieces) {
            while (p < pieces.size() && pieces[p] != piece.text) {
                ++p;
            }
        } else {
            std::string inner = nfa::word_key(piece.text).value_or(piece.text);
            if (!inner.empty() && inner.back() == '*') {
                inner.pop_back();
            }
            size_t at = std::string::npos;
            while (p < pieces.size() && !inner.empty() && (at = pieces[p].find(inner, offset)) == std::string::npos) {
                ++p;
                offset = 0;
            }
            if (at != std::string::npos) {
                parts[owner[p]].push_back(&piece);
                offset = at + inner.size();
                continue;
            }
            p = pieces.size();
        }
        if (p == pieces.size()) {
            throw std::runtime_error("CrisperWhisper forced alignment returned '" + piece.text +
                "', which does not follow the transcript");
        }
        parts[owner[p++]].push_back(&piece);
    }

    std::vector<CrisperWhisperTimedWord> out(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        auto & word = out[i];
        word.text = words[i].text;
        const auto it = parts.find(i);
        if (it == parts.end()) {
            word.start = words[i].start;
            word.end = words[i].start < 0 ? words[i].start : words[i].end;
            continue;
        }
        const auto & own = it->second;
        word.forced = true;
        word.start = own.front()->start;
        word.end = own.back()->end;
        word.kind = own.front()->kind;
        word.confidence = own.front()->confidence;
        for (const auto * piece : own) {
            word.confidence = std::min(word.confidence, piece->confidence);
            word.estimated = word.estimated || piece->estimated;
            word.phones.insert(word.phones.end(), piece->phones.begin(), piece->phones.end());
        }
    }
    place_unaligned(out);
    return out;
}

std::vector<CrisperWhisperAlignmentSegment> plan_alignment_segments(
    const std::vector<CrisperWhisperWord> & words, double duration, double target_sec) {
    const auto pauses = attention_pauses(words);
    const auto usable = [&](const Pause & pause) { return pause.middle > 0 && pause.middle < duration; };
    std::vector<size_t> cuts;  // indices into pauses
    double start = 0.0;
    size_t from = 0;
    while (target_sec > 0 && duration - start > 1.5 * target_sec) {
        std::optional<size_t> cut;
        for (size_t p = from; p < pauses.size(); ++p) {
            const auto & pause = pauses[p];
            if (!usable(pause) || pause.middle <= start || pause.middle < start + 0.5 * target_sec) {
                continue;
            }
            if (pause.middle > start + 1.5 * target_sec) {
                if (!cut) {
                    cut = p;
                }
                break;
            }
            if (!cut || pause.to - pause.from > pauses[*cut].to - pauses[*cut].from) {
                cut = p;
            }
        }
        if (!cut) {
            break;
        }
        cuts.push_back(*cut);
        start = pauses[*cut].middle;
        from = *cut + 1;
    }

    std::vector<CrisperWhisperAlignmentSegment> out(cuts.size() + 1);
    for (size_t i = 0; i < out.size(); ++i) {
        auto & segment = out[i];
        segment.first = i == 0 ? 0 : pauses[cuts[i - 1]].after + 1;
        const size_t end_word = i == cuts.size() ? words.size() : pauses[cuts[i]].after + 1;
        segment.count = end_word - segment.first;
        segment.context_first = 0;
        segment.start = 0.0;
        if (i > 0) {
            const double limit = pauses[cuts[i - 1]].from - kAlignmentContextSec;
            std::optional<size_t> edge;
            for (size_t p = cuts[i - 1]; p-- > 0;) {
                const auto & pause = pauses[p];
                if (!usable(pause) || pause.middle > limit) {
                    continue;
                }
                if (pause.middle < limit - kAlignmentContextSec) {
                    if (!edge) {
                        edge = p;
                    }
                    break;
                }
                if (!edge || pause.to - pause.from > pauses[*edge].to - pauses[*edge].from) {
                    edge = p;
                }
            }
            if (edge) {
                segment.context_first = pauses[*edge].after + 1;
                segment.start = pauses[*edge].middle;
            }
        }
        size_t context_end = words.size();
        segment.end = duration;
        if (i < cuts.size()) {
            const double limit = pauses[cuts[i]].to + kAlignmentContextSec;
            std::optional<size_t> edge;
            for (size_t p = cuts[i] + 1; p < pauses.size(); ++p) {
                const auto & pause = pauses[p];
                if (!usable(pause) || pause.middle < limit) {
                    continue;
                }
                if (pause.middle > limit + kAlignmentContextSec) {
                    if (!edge) {
                        edge = p;
                    }
                    break;
                }
                if (!edge || pause.to - pause.from > pauses[*edge].to - pauses[*edge].from) {
                    edge = p;
                }
            }
            if (edge) {
                context_end = pauses[*edge].after + 1;
                segment.end = pauses[*edge].middle;
            }
        }
        segment.context_count = context_end - segment.context_first;
    }
    return out;
}

std::vector<CrisperWhisperTimedWord> merge_aligned_segments(const std::vector<CrisperWhisperWord> & words,
    const std::vector<CrisperWhisperAlignmentSegment> & segments,
    const std::vector<std::optional<std::vector<CrisperWhisperTimedWord>>> & aligned) {
    if (aligned.size() != segments.size()) {
        throw std::runtime_error("CrisperWhisper forced alignment needs one result per segment");
    }
    std::vector<CrisperWhisperTimedWord> out(words.size());
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto & segment = segments[i];
        if (aligned[i] && aligned[i]->size() != segment.context_count) {
            throw std::runtime_error("CrisperWhisper forced alignment segment result has the wrong word count");
        }
        for (size_t k = 0; k < segment.count; ++k) {
            const size_t w = segment.first + k;
            if (aligned[i]) {
                out[w] = (*aligned[i])[segment.first - segment.context_first + k];
            } else {
                out[w].text = words[w].text;
                out[w].start = words[w].start;
                out[w].end = words[w].start < 0 ? words[w].start : words[w].end;
            }
        }
    }
    double last_end = 0.0;
    for (auto & word : out) {
        if (word.forced) {
            word.start = std::max(word.start, last_end);
            word.end = std::max(word.end, word.start);
            last_end = word.end;
        }
    }
    place_unaligned(out);
    return out;
}

}  // namespace engine::models::crisperwhisper
