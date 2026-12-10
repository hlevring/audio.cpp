#include "engine/models/crisperwhisper/model.h"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>

namespace engine::models::crisperwhisper {
namespace {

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
    // in-order match maps every aligned piece back to its word. Japanese pieces come back as their MeCab words
    // (a cut-off one ending in '*'), found in order inside the pieces.
    std::map<size_t, std::vector<const CrisperWhisperAlignedPiece *>> parts;
    size_t p = 0;
    size_t offset = 0;  // bytes of pieces[p] already matched (words_inside_pieces)
    for (const auto & piece : aligned) {
        if (!words_inside_pieces) {
            while (p < pieces.size() && pieces[p] != piece.text) {
                ++p;
            }
        } else {
            std::string inner = piece.text;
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
    // Keep the words without aligner output inside the gap between their neighbours, so the timeline runs forward
    // without moving an aligned word.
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
    return out;
}

}  // namespace engine::models::crisperwhisper
