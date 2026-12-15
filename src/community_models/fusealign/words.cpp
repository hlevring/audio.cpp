#include "engine/community_models/fusealign/words.h"

#include "unicode_tables.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

namespace engine::community_models::fusealign {
namespace {

// Strict UTF-8: no overlong forms, no surrogates, nothing above U+10FFFF. Decodes the code point at s[i] and
// advances i; throws std::invalid_argument on malformed input.
char32_t next_code_point(const std::string & s, size_t & i) {
    const auto byte = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char b0 = byte(i);
    if (b0 < 0x80) {
        ++i;
        return b0;
    }
    size_t n = 0;
    char32_t cp = 0;
    unsigned char lo = 0x80;  // allowed range of the second byte
    unsigned char hi = 0xBF;
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        n = 1;
        cp = b0 & 0x1F;
    } else if (b0 >= 0xE0 && b0 <= 0xEF) {
        n = 2;
        cp = b0 & 0x0F;
        if (b0 == 0xE0) {
            lo = 0xA0;  // overlong
        }
        if (b0 == 0xED) {
            hi = 0x9F;  // surrogates
        }
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
        n = 3;
        cp = b0 & 0x07;
        if (b0 == 0xF0) {
            lo = 0x90;  // overlong
        }
        if (b0 == 0xF4) {
            hi = 0x8F;  // above U+10FFFF
        }
    } else {
        throw std::invalid_argument("FuseAlign: invalid UTF-8 lead byte at offset " + std::to_string(i));
    }
    for (size_t k = 1; k <= n; ++k) {
        if (i + k >= s.size()) {
            throw std::invalid_argument("FuseAlign: truncated UTF-8 sequence at offset " + std::to_string(i));
        }
        const unsigned char b = byte(i + k);
        const unsigned char min = k == 1 ? lo : 0x80;
        const unsigned char max = k == 1 ? hi : 0xBF;
        if (b < min || b > max) {
            throw std::invalid_argument("FuseAlign: invalid UTF-8 continuation byte at offset " + std::to_string(i + k));
        }
        cp = (cp << 6) | (b & 0x3F);
    }
    i += n + 1;
    return cp;
}

template <size_t N>
bool in_ranges(const unicode::CodepointRange (&table)[N], char32_t cp) {
    const auto it = std::upper_bound(std::begin(table), std::end(table), static_cast<uint32_t>(cp),
                                     [](uint32_t value, const unicode::CodepointRange & r) { return value < r.lo; });
    return it != std::begin(table) && cp <= std::prev(it)->hi;
}

bool is_space(char32_t cp) {
    return in_ranges(unicode::SPACE_RANGES, cp);
}

}  // namespace

void check_utf8(const std::string & utf8) {
    for (size_t i = 0; i < utf8.size();) {
        next_code_point(utf8, i);
    }
}

std::vector<std::string> split_whitespace(const std::string & utf8) {
    std::vector<std::string> out;
    size_t piece = std::string::npos;  // start of the current piece
    for (size_t i = 0; i < utf8.size();) {
        const size_t at = i;
        if (is_space(next_code_point(utf8, i))) {
            if (piece != std::string::npos) {
                out.push_back(utf8.substr(piece, at - piece));
                piece = std::string::npos;
            }
        } else if (piece == std::string::npos) {
            piece = at;
        }
    }
    if (piece != std::string::npos) {
        out.push_back(utf8.substr(piece));
    }
    return out;
}

bool has_whitespace(const std::string & utf8) {
    bool found = false;
    for (size_t i = 0; i < utf8.size();) {
        found = is_space(next_code_point(utf8, i)) || found;
    }
    return found;
}

bool is_wordy(const std::string & utf8) {
    bool found = false;
    for (size_t i = 0; i < utf8.size();) {
        found = in_ranges(unicode::WORDY_RANGES, next_code_point(utf8, i)) || found;
    }
    return found;
}

size_t joined_text_bytes(const std::vector<std::string> & words) {
    if (words.empty()) {
        return 0;
    }
    size_t bytes = words.size() - 1;
    for (const auto & word : words) {
        bytes += word.size();
    }
    return bytes;
}

std::vector<Interval> fill_unplaced(const std::vector<std::optional<Interval>> & intervals, double duration) {
    std::vector<std::optional<Interval>> filled = intervals;
    size_t index = 0;
    while (index < filled.size()) {
        if (filled[index].has_value()) {
            ++index;
            continue;
        }
        const size_t lo = index;
        while (index < filled.size() && !filled[index].has_value()) {
            ++index;
        }
        const double left = lo > 0 ? filled[lo - 1]->second : 0.0;
        const double right = index < filled.size() ? filled[index]->first : duration;
        const double width = (right - left) / static_cast<double>(index - lo);
        for (size_t offset = 0; offset < index - lo; ++offset) {
            const double start = left + static_cast<double>(offset) * width;
            const double end = lo + offset + 1 == index ? right : left + static_cast<double>(offset + 1) * width;
            filled[lo + offset] = Interval{start, end};
        }
    }
    std::vector<Interval> out;
    out.reserve(filled.size());
    for (const auto & interval : filled) {
        out.push_back(*interval);
    }
    return out;
}

}  // namespace engine::community_models::fusealign
