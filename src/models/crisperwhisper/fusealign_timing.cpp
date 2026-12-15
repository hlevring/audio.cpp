#include "engine/models/crisperwhisper/model.h"

#include "engine/community_models/fusealign/words.h"

#include <utf8proc.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::crisperwhisper {
namespace {

constexpr double kSoundTagMinSec = 0.15;
constexpr double kSliceMarginSec = 1.0;

bool is_tag(const std::string & word) {
    return word.size() >= 2 && word.front() == '[' && word.back() == ']';
}

std::string ascii_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// Unicode general category P* (punctuation) or S* (symbol).
bool is_punctuation_or_symbol(utf8proc_int32_t cp) {
    switch (utf8proc_category(cp)) {
        case UTF8PROC_CATEGORY_PC:
        case UTF8PROC_CATEGORY_PD:
        case UTF8PROC_CATEGORY_PS:
        case UTF8PROC_CATEGORY_PE:
        case UTF8PROC_CATEGORY_PI:
        case UTF8PROC_CATEGORY_PF:
        case UTF8PROC_CATEGORY_PO:
        case UTF8PROC_CATEGORY_SM:
        case UTF8PROC_CATEGORY_SC:
        case UTF8PROC_CATEGORY_SK:
        case UTF8PROC_CATEGORY_SO:
            return true;
        default:
            return false;
    }
}

// Byte offsets of the code points of a UTF-8 string (plus its size), or nothing for invalid UTF-8.
std::optional<std::vector<std::pair<size_t, utf8proc_int32_t>>> code_points(const std::string & text) {
    std::vector<std::pair<size_t, utf8proc_int32_t>> out;
    const auto * data = reinterpret_cast<const utf8proc_uint8_t *>(text.data());
    size_t at = 0;
    while (at < text.size()) {
        utf8proc_int32_t cp = 0;
        const auto n = utf8proc_iterate(data + at, static_cast<utf8proc_ssize_t>(text.size() - at), &cp);
        if (n <= 0) {
            return std::nullopt;
        }
        out.emplace_back(at, cp);
        at += static_cast<size_t>(n);
    }
    return out;
}

}  // namespace

std::optional<std::string> fusealign_token(const std::string & word) {
    const std::string lower = ascii_lower(word);
    if (lower == "[uh]") {
        return std::string("uh");
    }
    if (lower == "[um]") {
        return std::string("um");
    }
    if (is_tag(word)) {
        return std::nullopt;
    }
    const auto points = code_points(word);
    if (!points) {
        return std::nullopt;
    }
    size_t lo = 0;
    size_t hi = points->size();
    while (lo < hi && is_punctuation_or_symbol((*points)[lo].second)) {
        ++lo;
    }
    while (hi > lo && is_punctuation_or_symbol((*points)[hi - 1].second)) {
        --hi;
    }
    if (lo == hi) {
        return std::nullopt;
    }
    const size_t begin = (*points)[lo].first;
    const size_t end = hi < points->size() ? (*points)[hi].first : word.size();
    std::string token = word.substr(begin, end - begin);
    // FuseAlign places only tokens with a letter or digit; others would only take transcript bytes.
    if (!community_models::fusealign::is_wordy(token)) {
        return std::nullopt;
    }
    return token;
}

std::vector<CrisperWhisperAlignmentSegment> plan_fusealign_segments(const std::vector<CrisperWhisperWord> & words,
    const std::vector<std::optional<std::string>> & tokens, double duration, double max_sec, size_t max_bytes) {
    if (tokens.size() != words.size()) {
        throw std::runtime_error("CrisperWhisper FuseAlign planning needs one token slot per word");
    }
    // The words with a token and their attention spans.
    std::vector<size_t> index;
    std::vector<std::pair<double, double>> spans;
    std::vector<size_t> bytes;  // prefix sums of token bytes
    bytes.push_back(0);
    double last_end = 0.0;
    for (size_t i = 0; i < words.size(); ++i) {
        if (words[i].start >= 0) {
            last_end = std::max(last_end, words[i].end);
        }
        if (!tokens[i]) {
            continue;
        }
        index.push_back(i);
        spans.emplace_back(words[i].start >= 0 ? std::make_pair(words[i].start, words[i].end)
                                               : std::make_pair(last_end, last_end));
        bytes.push_back(bytes.back() + tokens[i]->size());
    }
    const size_t n = index.size();
    const auto joined = [&](size_t lo, size_t k) { return bytes[k] - bytes[lo] + (k - lo - 1); };
    const auto fits = [&](size_t lo, size_t k) {
        return spans[k - 1].second - spans[lo].first <= max_sec && joined(lo, k) <= max_bytes;
    };
    std::vector<std::pair<size_t, size_t>> runs;  // [lo, k) over the token words
    size_t lo = 0;
    while (lo < n) {
        if (fits(lo, n)) {
            runs.emplace_back(lo, n);
            break;
        }
        std::vector<size_t> candidates;
        for (size_t k = lo + 1; k < n; ++k) {
            if (fits(lo, k)) {
                candidates.push_back(k);
            }
        }
        if (candidates.empty()) {
            candidates.push_back(lo + 1);
        }
        std::vector<size_t> late;
        for (const size_t k : candidates) {
            if (spans[k - 1].second - spans[lo].first >= max_sec / 2) {
                late.push_back(k);
            }
        }
        if (late.empty()) {
            late = candidates;
        }
        size_t cut = late.front();
        for (const size_t k : late) {
            if (spans[k].first - spans[k - 1].second > spans[cut].first - spans[cut - 1].second) {
                cut = k;
            }
        }
        runs.emplace_back(lo, cut);
        lo = cut;
    }

    std::vector<CrisperWhisperAlignmentSegment> out;
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto [first, last] = runs[r];
        CrisperWhisperAlignmentSegment segment;
        segment.first = r == 0 ? 0 : index[first];
        const size_t end_word = r + 1 < runs.size() ? index[runs[r + 1].first] : words.size();
        segment.count = end_word - segment.first;
        segment.context_first = segment.first;
        segment.context_count = segment.count;
        const double start = spans[first].first;
        const double end = spans[last - 1].second;
        const double before = first > 0 ? spans[first - 1].second : 0.0;
        const double after = last < n ? spans[last].first : duration;
        segment.start = std::max(0.0, start - std::clamp((start - before) / 2, 0.0, kSliceMarginSec));
        segment.end = std::min(duration, end + std::clamp((after - end) / 2, 0.0, kSliceMarginSec));
        out.push_back(segment);
    }
    if (out.empty() && !words.empty()) {
        // No word has a token: one run of everything, aligned on nothing.
        CrisperWhisperAlignmentSegment segment;
        segment.count = segment.context_count = words.size();
        segment.end = duration;
        out.push_back(segment);
    }
    return out;
}

void finish_fusealign_timing(std::vector<CrisperWhisperTimedWord> & words, double duration) {
    for (size_t i = 0; i < words.size(); ++i) {
        auto & word = words[i];
        if (word.forced || !is_tag(word.text) || word.end - word.start >= kSoundTagMinSec) {
            continue;
        }
        const double lo = i > 0 ? words[i - 1].end : 0.0;
        double hi = duration;
        for (size_t j = i + 1; j < words.size(); ++j) {
            if (words[j].forced) {
                hi = words[j].start;
                break;
            }
        }
        const double end = std::min(word.start + kSoundTagMinSec, hi);
        word.start = std::max(std::min(word.start, end - kSoundTagMinSec), lo);
        word.end = std::max(end, word.start);
    }
    for (size_t i = 1; i < words.size(); ++i) {
        words[i].start = std::max(words[i].start, words[i - 1].end);
        words[i].end = std::max(words[i].end, words[i].start);
    }
}

}  // namespace engine::models::crisperwhisper
