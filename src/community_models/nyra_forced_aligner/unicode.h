#pragma once

#include <string>
#include <vector>

// Code-point helpers that reproduce the Python string semantics of the
// reference (str.split, str.lower, str.isalpha, re \w, unicodedata names).
namespace engine::community_models::nyra_forced_aligner::unicode {

using CodePoints = std::u32string;

CodePoints decode(const std::string & text);  // invalid bytes become U+FFFD
std::string encode(const CodePoints & cps);
std::string encode(char32_t cp);

bool is_word(char32_t cp);   // re \w for str patterns
bool is_alpha(char32_t cp);  // str.isalpha
bool is_space(char32_t cp);  // str.split() separators
bool is_alpha(const CodePoints & s);  // non-empty and every code point is_alpha
// unicodedata.name(cp) starts with "LATIN" (units.scripts / speakable).
bool is_latin_letter(char32_t cp);
// "CJK" occurs in unicodedata.name(cp).
bool is_cjk_named(char32_t cp);
// Every letter of `s` has a LATIN name: units.speakable(s, lang) returns s
// unchanged for a language without a native script.
bool is_latin_only(const CodePoints & s);

// str.lower(): simple case mapping plus U+0130 -> "i\u0307" and the final sigma.
CodePoints lower(const CodePoints & s);
std::string lower(const std::string & text);

std::vector<CodePoints> split(const CodePoints & text);
CodePoints nfc(const CodePoints & s);
CodePoints nfd(const CodePoints & s);

// units.fix_mojibake for one whitespace-free word.
CodePoints fix_mojibake(const CodePoints & word);

bool starts_with(const CodePoints & s, const CodePoints & prefix);
bool ends_with(const CodePoints & s, const CodePoints & suffix);
CodePoints remove_all(const CodePoints & s, char32_t cp);

}  // namespace engine::community_models::nyra_forced_aligner::unicode
