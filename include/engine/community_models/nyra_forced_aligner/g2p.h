#pragma once

#include "engine/community_models/nyra_forced_aligner/mecab.h"
#include "engine/community_models/nyra_forced_aligner/word_table.h"

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Rule- and dictionary-based pronunciations of the reference's lang/ package,
// without its eSpeak NG and pykakasi fallbacks. A result is IPA units before
// they are fitted onto the model's phones; nullopt where the reference would
// fall back to eSpeak NG (or pykakasi).
namespace engine::community_models::nyra_forced_aligner {

using Units = std::vector<std::string>;

// german.py: nyra's pronunciation dictionary (first pronunciation per word)
// and the phoneme recognizer's mapping from g2p.json.
struct GermanG2P {
    WordTable dictionary;  // word -> space-separated dictionary phonemes
    std::unordered_map<std::string, Units> map;
    std::unordered_set<std::string> drop;
    bool collapse_repeats = false;
};

std::optional<Units> german_units(const GermanG2P & g2p, const std::string & word);

// korean.py pronounce(): hangul syllables with the standard pronunciation rules.
std::optional<Units> korean_units(const std::string & word);

// ukrainian.py pronounce(): Cyrillic spelling rules.
std::optional<Units> ukrainian_units(const std::string & word);

// japanese.py kana_units(): katakana / hiragana reading -> units.
std::optional<Units> kana_units(const std::string & kana);
// japanese.py romaji_kana() and latin_kana().
std::optional<std::string> romaji_kana(const std::string & word);
std::string latin_kana(const std::string & word);

// japanese.py JapaneseG2P.chunk(): one transcript token (a phrase) ->
// (word key "<surface>_<reading>", units) per MeCab word; the key is the bare
// surface when there is no reading. A trailing '*' (cut-off) is read from the
// first of `following` that starts with it and stays on the last key.
std::vector<std::pair<std::string, std::optional<Units>>> japanese_chunk(
    const MecabDictionary & dictionary,
    const std::string & chunk,
    const std::vector<std::string> & following);

}  // namespace engine::community_models::nyra_forced_aligner
