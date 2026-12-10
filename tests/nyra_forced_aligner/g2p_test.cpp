// Expected values come from the reference implementation (nyra-forced-aligner 0.3.2, nyra_align.lang).

#include "engine/community_models/nyra_forced_aligner/g2p.h"
#include "engine/community_models/nyra_forced_aligner/ipa.h"
#include "engine/community_models/nyra_forced_aligner/text.h"
#include "engine/community_models/nyra_forced_aligner/word_table.h"
#include "test_assert.h"

#include <cstdio>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace nfa = engine::community_models::nyra_forced_aligner;

using engine::test::require;
using engine::test::require_eq;

std::string describe(const std::optional<nfa::Units> & units) {
    if (!units.has_value()) {
        return "nullopt";
    }
    std::string out = "[";
    for (const auto & u : *units) {
        out += (out.size() > 1 ? " " : "") + u;
    }
    return out + "]";
}

void require_units(const std::optional<nfa::Units> & actual, const std::optional<nfa::Units> & expected,
                   const std::string & label) {
    require(actual == expected, label + ": expected " + describe(expected) + ", got " + describe(actual));
}

void test_word_table() {
    const auto table = nfa::WordTable::from_tsv("zebra\tz\nabc\ta b c\nno tab line\nabc\tsecond\nä\tæ\n");
    require_eq(table.size(), size_t{4}, "lines with a tab");
    require(table.find("abc") == std::optional<std::string_view>("a b c"), "first line wins");
    require(table.find("zebra") == std::optional<std::string_view>("z"), "unsorted input is sorted");
    require(table.find("ä") == std::optional<std::string_view>("æ"), "UTF-8 key");
    require(!table.find("ab").has_value(), "prefix is not a match");
    require(!nfa::WordTable{}.find("abc").has_value(), "empty table");
}

void test_german() {
    nfa::GermanG2P g2p;
    g2p.dictionary = nfa::WordTable::from_tsv("haus\th aʊ s\ndass\td a s s\näh\t<uh>\nleer\t\nboot\tb o: t\n");
    g2p.map = {{"aʊ", {"a", "ʊ"}}};
    g2p.drop = {"ʔ"};
    g2p.collapse_repeats = true;
    require_units(nfa::german_units(g2p, "haus"), nfa::Units{"h", "a", "ʊ", "s"}, "mapped diphthong");
    require_units(nfa::german_units(g2p, "dass"), nfa::Units{"d", "a", "s"}, "repeats collapsed");
    require_units(nfa::german_units(g2p, "boot*"), nfa::Units{"b", "oː", "t"}, "length mark, cut-off star");
    require_units(nfa::german_units(g2p, "äh"), nfa::Units{"FUH"}, "vocal sound unit");
    require_units(nfa::german_units(g2p, "leer"), nfa::Units{"ə"}, "empty entry keeps a schwa");
    require_units(nfa::german_units(g2p, "haus-boot"), nfa::Units{"h", "a", "ʊ", "s", "b", "oː", "t"},
                  "hyphen parts");
    require_units(nfa::german_units(g2p, "haus-maus"), std::nullopt, "unknown part goes to eSpeak");
    require_units(nfa::german_units(g2p, "мир"), std::nullopt, "other scripts are not transliterated");
}

void test_korean() {
    const std::vector<std::pair<std::string, std::optional<nfa::Units>>> cases = {
        {"같이", nfa::Units{"k", "a", "tɕʰ", "i"}},
        {"좋다", nfa::Units{"tɕ", "o", "tʰ", "a"}},
        {"읽다", nfa::Units{"i", "k", "t͈", "a"}},
        {"한국어", nfa::Units{"h", "a", "n", "ɡ", "u", "ɡ", "ʌ"}},
        {"신라", nfa::Units{"s", "i", "l", "l", "a"}},
        {"국물", nfa::Units{"k", "u", "ŋ", "m", "u", "l"}},
        {"닭", nfa::Units{"t", "a", "k"}},
        {"abc", std::nullopt},
    };
    for (const auto & [word, expected] : cases) {
        require_units(nfa::korean_units(word), expected, "korean " + word);
    }
}

void test_ukrainian() {
    const std::vector<std::pair<std::string, std::optional<nfa::Units>>> cases = {
        {"сьогодні", nfa::Units{"sʲ", "o", "ɦ", "o", "dʲ", "nʲ", "i"}},
        {"вчиться", nfa::Units{"ʋ", "tʃ", "ɪ", "tsʲ", "tsʲ", "a"}},
        {"смієшся", nfa::Units{"s", "mʲ", "i", "j", "ɛ", "s", "s", "a"}},
        {"любов", nfa::Units{"lʲ", "u", "b", "o", "w"}},
        {"з'їсти", nfa::Units{"z", "j", "i", "s", "t", "ɪ"}},
        {"hello", std::nullopt},
    };
    for (const auto & [word, expected] : cases) {
        require_units(nfa::ukrainian_units(word), expected, "ukrainian " + word);
    }
}

void test_japanese_kana() {
    const std::vector<std::pair<std::string, std::optional<nfa::Units>>> cases = {
        {"キョー", nfa::Units{"kʲ", "oː"}},
        {"がっこう", nfa::Units{"ɡ", "a", "k", "k", "o", "ɯ"}},
        {"シンブン", nfa::Units{"ɕ", "i", "ɴ", "b", "ɯ", "ɴ"}},
        {"ウィスキー", nfa::Units{"w", "i", "s", "ɯ", "k", "iː"}},
        {"アッ", nfa::Units{"a", "ʔ"}},
        {"オオサカ", nfa::Units{"oː", "s", "a", "k", "a"}},
        {"ティー", nfa::Units{"t", "iː"}},
        {"漢字", std::nullopt},
    };
    for (const auto & [kana, expected] : cases) {
        require_units(nfa::kana_units(kana), expected, "kana " + kana);
    }
    require(nfa::romaji_kana("tanaka") == std::optional<std::string>("タナカ"), "romaji tanaka");
    require(nfa::romaji_kana("kenji") == std::optional<std::string>("ケンジ"), "romaji kenji");
    require(nfa::romaji_kana("kitte") == std::optional<std::string>("キッテ"), "romaji geminate");
    require(nfa::romaji_kana("shinbun") == std::optional<std::string>("シンブン"), "romaji moraic n");
    require(!nfa::romaji_kana("github").has_value(), "github is not romaji");
    require_eq(nfa::latin_kana("gmail"), std::string("ジーメール"), "loan word");
    require_eq(nfa::latin_kana("www"), std::string("ダブリューダブリューダブリュー"), "letter names");
    require_eq(nfa::latin_kana("Tanaka"), std::string("タナカ"), "romaji, case-insensitive");
    require_eq(nfa::latin_kana("x"), std::string("エックス"), "single letter");
}

void test_nearest_units() {
    using Inventory = std::vector<std::string>;
    require(nfa::nearest_units("ʏ", Inventory{"a", "e", "i", "o", "u", "y", "ø"}) == Inventory{"y"}, "nearest vowel");
    require(nfa::nearest_units("ʊɐ", Inventory{"a", "ɐ", "e", "i", "o", "u", "ʊ"}) == (Inventory{"ʊ", "ɐ"}),
            "one unit per segment");
    require(nfa::nearest_units("tʰ", Inventory{"d", "k", "p", "t"}) == Inventory{"t"}, "aspiration dropped");
    require(nfa::nearest_units("ʔ", Inventory{"a", "k", "t"}).empty(), "glottal stop without one in the inventory");
}

void test_normalize() {
    require_eq(nfa::normalize_transcript("geÃ§en Ă©t\u00e9"), std::string("geçen Ă©té"), "cp1252 mojibake repaired");
    require_eq(nfa::normalize_transcript("Ð¼Ð¸Ñ€"), std::string("мир"), "Cyrillic mojibake repaired");
    require_eq(nfa::normalize_transcript("naïve café"), std::string("naïve café"), "clean text unchanged");
    require_eq(nfa::normalize_transcript("дня́ за́мок", true), std::string("дня замок"), "stress marks stripped");
    require_eq(nfa::normalize_transcript("ёлка", true), std::string("ёлка"), "ё is a letter, not a stress mark");
}

}  // namespace

int main() {
    try {
        test_word_table();
        test_german();
        test_korean();
        test_ukrainian();
        test_japanese_kana();
        test_nearest_units();
        test_normalize();
        std::cout << "nyra_forced_aligner_g2p_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "nyra_forced_aligner_g2p_test: %s\n", error.what());
        return 1;
    }
}
