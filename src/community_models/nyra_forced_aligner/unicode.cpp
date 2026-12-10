#include "unicode.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <stdexcept>

#include <utf8proc.h>

namespace engine::community_models::nyra_forced_aligner::unicode {

namespace {

struct CodeRange {
    char32_t first;
    char32_t last;
};

// Generated from Python 3.12 unicodedata (Unicode 15.0): letters whose name
// starts with LATIN, and code points whose name contains CJK.
constexpr CodeRange kLatinLetters[] = {
    {0x41, 0x5A}, {0x61, 0x7A}, {0xC0, 0xD6}, {0xD8, 0xF6}, {0xF8, 0x2AF}, {0x1D00, 0x1D25}, {0x1D62, 0x1D65},
    {0x1D6B, 0x1D77}, {0x1D79, 0x1D9A}, {0x1E00, 0x1EFF}, {0x2090, 0x209C}, {0x2184, 0x2184}, {0x2C60, 0x2C7C},
    {0x2C7E, 0x2C7F}, {0xA722, 0xA76F}, {0xA771, 0xA787}, {0xA78B, 0xA7CA}, {0xA7D0, 0xA7D1}, {0xA7D3, 0xA7D3},
    {0xA7D5, 0xA7D9}, {0xA7F5, 0xA7F7}, {0xA7FA, 0xA7FF}, {0xAB30, 0xAB5A}, {0xAB60, 0xAB64}, {0xAB66, 0xAB68},
    {0xFB00, 0xFB06}, {0x1DF00, 0x1DF1E}, {0x1DF25, 0x1DF2A},
};
constexpr CodeRange kCjkNamed[] = {
    {0x2E80, 0x2E99}, {0x2E9B, 0x2EF3}, {0x31C0, 0x31E3}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xF900, 0xFA6D},
    {0xFA70, 0xFAD9}, {0x1F210, 0x1F212}, {0x1F214, 0x1F23B}, {0x1F240, 0x1F248}, {0x20000, 0x2A6DF},
    {0x2A700, 0x2B739}, {0x2B740, 0x2B81D}, {0x2B820, 0x2CEA1}, {0x2CEB0, 0x2EBE0}, {0x2F800, 0x2FA1D},
    {0x30000, 0x3134A}, {0x31350, 0x323AF},
};

template <size_t N>
bool in_ranges(const CodeRange (&ranges)[N], char32_t cp) {
    const auto it = std::upper_bound(std::begin(ranges), std::end(ranges), cp,
                                     [](char32_t value, const CodeRange & r) { return value < r.first; });
    return it != std::begin(ranges) && cp <= std::prev(it)->last;
}

// High halves (0x80-0xFF) of the Windows code pages; 0 = undefined byte.
constexpr char16_t kCp1252[128] = {
    0x20AC, 0, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0, 0x017D, 0,
    0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0, 0x017E, 0x0178,
    0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF,
    0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5, 0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF,
    0x00C0, 0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB, 0x00CC, 0x00CD, 0x00CE, 0x00CF,
    0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6, 0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF,
    0x00E0, 0x00E1, 0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC, 0x00ED, 0x00EE, 0x00EF,
    0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7, 0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
};
constexpr char16_t kCp1250[128] = {
    0x20AC, 0, 0x201A, 0, 0x201E, 0x2026, 0x2020, 0x2021, 0, 0x2030, 0x0160, 0x2039, 0x015A, 0x0164, 0x017D, 0x0179,
    0, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0, 0x2122, 0x0161, 0x203A, 0x015B, 0x0165, 0x017E, 0x017A,
    0x00A0, 0x02C7, 0x02D8, 0x0141, 0x00A4, 0x0104, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x015E, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x017B,
    0x00B0, 0x00B1, 0x02DB, 0x0142, 0x00B4, 0x00B5, 0x00B6, 0x00B7, 0x00B8, 0x0105, 0x015F, 0x00BB, 0x013D, 0x02DD, 0x013E, 0x017C,
    0x0154, 0x00C1, 0x00C2, 0x0102, 0x00C4, 0x0139, 0x0106, 0x00C7, 0x010C, 0x00C9, 0x0118, 0x00CB, 0x011A, 0x00CD, 0x00CE, 0x010E,
    0x0110, 0x0143, 0x0147, 0x00D3, 0x00D4, 0x0150, 0x00D6, 0x00D7, 0x0158, 0x016E, 0x00DA, 0x0170, 0x00DC, 0x00DD, 0x0162, 0x00DF,
    0x0155, 0x00E1, 0x00E2, 0x0103, 0x00E4, 0x013A, 0x0107, 0x00E7, 0x010D, 0x00E9, 0x0119, 0x00EB, 0x011B, 0x00ED, 0x00EE, 0x010F,
    0x0111, 0x0144, 0x0148, 0x00F3, 0x00F4, 0x0151, 0x00F6, 0x00F7, 0x0159, 0x016F, 0x00FA, 0x0171, 0x00FC, 0x00FD, 0x0163, 0x02D9,
};

enum class Codec { Cp1252, Latin1, Cp1250 };

std::optional<std::string> encode_single_byte(const CodePoints & s, Codec codec) {
    std::string out;
    out.reserve(s.size());
    for (const char32_t cp : s) {
        if (cp < 0x80 || (codec == Codec::Latin1 && cp < 0x100)) {
            out.push_back(static_cast<char>(cp));
            continue;
        }
        if (codec == Codec::Latin1) {
            return std::nullopt;
        }
        const char16_t * table = codec == Codec::Cp1252 ? kCp1252 : kCp1250;
        const char16_t * hit = std::find(table, table + 128, static_cast<char16_t>(cp));
        if (cp > 0xFFFF || hit == table + 128) {
            return std::nullopt;
        }
        out.push_back(static_cast<char>(0x80 + (hit - table)));
    }
    return out;
}

// Python's strict UTF-8 decoder: no overlongs, surrogates or truncated sequences.
std::optional<CodePoints> decode_strict(const std::string & bytes) {
    CodePoints out;
    size_t i = 0;
    while (i < bytes.size()) {
        const auto b0 = static_cast<unsigned char>(bytes[i]);
        size_t n = 0;
        char32_t cp = 0;
        char32_t min = 0;
        if (b0 < 0x80) {
            out.push_back(b0);
            ++i;
            continue;
        } else if ((b0 & 0xE0) == 0xC0) {
            n = 2, cp = b0 & 0x1F, min = 0x80;
        } else if ((b0 & 0xF0) == 0xE0) {
            n = 3, cp = b0 & 0x0F, min = 0x800;
        } else if ((b0 & 0xF8) == 0xF0) {
            n = 4, cp = b0 & 0x07, min = 0x10000;
        } else {
            return std::nullopt;
        }
        if (i + n > bytes.size()) {
            return std::nullopt;
        }
        for (size_t k = 1; k < n; ++k) {
            const auto b = static_cast<unsigned char>(bytes[i + k]);
            if ((b & 0xC0) != 0x80) {
                return std::nullopt;
            }
            cp = (cp << 6) | (b & 0x3F);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            return std::nullopt;
        }
        out.push_back(cp);
        i += n;
    }
    return out;
}

// re "[ÃÄÅĂÂÐ][\u0080-ſ]"
bool has_mojibake(const CodePoints & s) {
    static const CodePoints leads = U"\u00C3\u00C4\u00C5\u0102\u00C2\u00D0";
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        if (leads.find(s[i]) != CodePoints::npos && s[i + 1] >= 0x80 && s[i + 1] <= 0x17F) {
            return true;
        }
    }
    return false;
}

utf8proc_propval_t category(char32_t cp) {
    return utf8proc_category(static_cast<utf8proc_int32_t>(cp));
}

bool is_cased(char32_t cp) {
    const auto c = category(cp);
    return c == UTF8PROC_CATEGORY_LU || c == UTF8PROC_CATEGORY_LL || c == UTF8PROC_CATEGORY_LT;
}

bool is_case_ignorable(char32_t cp) {
    switch (category(cp)) {
        case UTF8PROC_CATEGORY_MN:
        case UTF8PROC_CATEGORY_ME:
        case UTF8PROC_CATEGORY_CF:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_SK:
            return true;
        default:
            break;
    }
    static const CodePoints word_break_mid = U"'.:\u00B7\u0387\u05F4\u2018\u2019\u2024\u2027\uFE13\uFE52\uFE55\uFF07\uFF0E\uFF1A";
    return word_break_mid.find(cp) != CodePoints::npos;
}

// Unicode Final_Sigma: preceded by a cased letter and not followed by one
// (case-ignorable code points skipped in both directions).
bool is_final_sigma(const CodePoints & s, size_t i) {
    size_t j = i;
    bool before = false;
    while (j > 0) {
        --j;
        if (!is_case_ignorable(s[j])) {
            before = is_cased(s[j]);
            break;
        }
    }
    if (!before) {
        return false;
    }
    for (size_t k = i + 1; k < s.size(); ++k) {
        if (!is_case_ignorable(s[k])) {
            return !is_cased(s[k]);
        }
    }
    return true;
}

CodePoints normalize(const CodePoints & s, bool compose) {
    const std::string utf8 = encode(s);
    utf8proc_uint8_t * mapped = compose ? utf8proc_NFC(reinterpret_cast<const utf8proc_uint8_t *>(utf8.c_str()))
                                        : utf8proc_NFD(reinterpret_cast<const utf8proc_uint8_t *>(utf8.c_str()));
    if (mapped == nullptr) {
        throw std::runtime_error("nyra forced aligner could not normalise the transcript");
    }
    CodePoints out = decode(reinterpret_cast<const char *>(mapped));
    std::free(mapped);
    return out;
}

}  // namespace

CodePoints decode(const std::string & text) {
    CodePoints out;
    out.reserve(text.size());
    const auto * bytes = reinterpret_cast<const utf8proc_uint8_t *>(text.data());
    utf8proc_ssize_t pos = 0;
    const auto size = static_cast<utf8proc_ssize_t>(text.size());
    while (pos < size) {
        utf8proc_int32_t cp = 0;
        const utf8proc_ssize_t n = utf8proc_iterate(bytes + pos, size - pos, &cp);
        if (n <= 0) {
            out.push_back(0xFFFD);
            ++pos;
            continue;
        }
        out.push_back(static_cast<char32_t>(cp));
        pos += n;
    }
    return out;
}

std::string encode(const CodePoints & cps) {
    std::string out;
    out.reserve(cps.size());
    utf8proc_uint8_t buffer[4];
    for (const char32_t cp : cps) {
        const utf8proc_ssize_t n = utf8proc_encode_char(static_cast<utf8proc_int32_t>(cp), buffer);
        out.append(reinterpret_cast<const char *>(buffer), static_cast<size_t>(n));
    }
    return out;
}

std::string encode(char32_t cp) {
    return encode(CodePoints(1, cp));
}

bool is_word(char32_t cp) {
    if (cp == U'_') {
        return true;
    }
    switch (category(cp)) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO:
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO:
            return true;
        default:
            return false;
    }
}

bool is_alpha(char32_t cp) {
    switch (category(cp)) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO:
            return true;
        default:
            return false;
    }
}

bool is_alpha(const CodePoints & s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char32_t cp) { return is_alpha(cp); });
}

bool is_space(char32_t cp) {
    if ((cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F) || cp == 0x85) {
        return true;
    }
    switch (category(cp)) {
        case UTF8PROC_CATEGORY_ZS:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP:
            return true;
        default:
            return false;
    }
}

bool is_latin_letter(char32_t cp) {
    return in_ranges(kLatinLetters, cp);
}

bool is_cjk_named(char32_t cp) {
    return in_ranges(kCjkNamed, cp);
}

bool is_latin_only(const CodePoints & s) {
    return std::all_of(s.begin(), s.end(), [](char32_t cp) { return !is_alpha(cp) || is_latin_letter(cp); });
}

CodePoints lower(const CodePoints & s) {
    CodePoints out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        const char32_t cp = s[i];
        if (cp == 0x130) {
            out += U"i\u0307";
        } else if (cp == 0x3A3 && is_final_sigma(s, i)) {
            out.push_back(0x3C2);
        } else {
            out.push_back(static_cast<char32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(cp))));
        }
    }
    return out;
}

std::string lower(const std::string & text) {
    return encode(lower(decode(text)));
}

std::vector<CodePoints> split(const CodePoints & text) {
    std::vector<CodePoints> out;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && is_space(text[i])) {
            ++i;
        }
        size_t j = i;
        while (j < text.size() && !is_space(text[j])) {
            ++j;
        }
        if (j > i) {
            out.emplace_back(text.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

CodePoints nfc(const CodePoints & s) {
    return normalize(s, true);
}

CodePoints nfd(const CodePoints & s) {
    return normalize(s, false);
}

CodePoints fix_mojibake(const CodePoints & word) {
    if (!has_mojibake(word)) {
        return word;
    }
    for (const Codec codec : {Codec::Cp1252, Codec::Latin1, Codec::Cp1250}) {
        const auto bytes = encode_single_byte(word, codec);
        if (!bytes.has_value()) {
            continue;
        }
        auto fixed = decode_strict(*bytes);
        if (fixed.has_value() && !has_mojibake(*fixed)) {
            return *fixed;
        }
    }
    return word;
}

bool starts_with(const CodePoints & s, const CodePoints & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const CodePoints & s, const CodePoints & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

CodePoints remove_all(const CodePoints & s, char32_t cp) {
    CodePoints out;
    out.reserve(s.size());
    for (const char32_t c : s) {
        if (c != cp) {
            out.push_back(c);
        }
    }
    return out;
}

}  // namespace engine::community_models::nyra_forced_aligner::unicode
