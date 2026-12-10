#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

// MeCab part-of-speech classes the Japanese G2P filters on (feature pos1).
enum class MecabPos : int32_t {
    Other = 0,
    Symbol = 1,      // 補助記号 / 記号
    Whitespace = 2,  // 空白
};

struct MecabEntry {
    int16_t left_id = 0;
    int16_t right_id = 0;
    int16_t cost = 0;
    int32_t pron = -1;  // index into MecabDictionary::prons; -1: no pronunciation feature (or "*")
    MecabPos pos = MecabPos::Other;
};

// A character category's unknown-word entries: [begin, begin + count) of
// MecabDictionary::unknown.
struct MecabCategory {
    int32_t unknown_begin = 0;
    int32_t unknown_count = 0;
};

// The parts of a compiled MeCab dictionary (unidic-lite) that word
// segmentation needs: the Darts double array over the surface forms, the
// entries' connection ids and costs, the connection matrix, the character
// categories and unknown-word entries, and each entry's pronunciation.
struct MecabDictionary {
    std::vector<int32_t> darts;  // (base, check) pairs
    std::vector<MecabEntry> entries;
    std::vector<MecabEntry> unknown;
    int32_t left_size = 0;   // matrix.bin lsize
    int32_t right_size = 0;  // matrix.bin rsize
    std::vector<int16_t> matrix;
    std::vector<uint32_t> char_info;  // char.bin: one packed CharInfo per UCS-2 code point below 0xFFFF
    std::vector<MecabCategory> categories;
    std::vector<std::string> prons;
    int32_t max_grouping_size = 24;
};

struct MecabWord {
    std::string surface;
    std::optional<std::string> pron;  // katakana pronunciation feature
    MecabPos pos = MecabPos::Other;
};

// The best path of MeCab's lattice (fugashi Tagger()(text)), BOS/EOS excluded.
std::vector<MecabWord> mecab_tokenize(const MecabDictionary & dictionary, const std::string & text);

}  // namespace engine::community_models::nyra_forced_aligner
