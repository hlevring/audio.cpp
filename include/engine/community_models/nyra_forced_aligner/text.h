#pragma once

#include "engine/community_models/nyra_forced_aligner/model.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

// One transcript token to align (word or event tag).
struct Token {
    std::string word;      // lexicon form actually aligned
    std::string original;  // token as written in the transcript
    PronunciationList prons;
    int32_t index = 0;
    bool estimated = false;  // no pronunciation: aligned as any sequence of speech phones
};

struct Tokenization {
    std::vector<Token> tokens;
    std::vector<std::string> skipped;  // tokens left out of the alignment
};

// What to do with words no pronunciation source covers.
enum class UnknownWords {
    Skip,      // leave them out, as the reference does when eSpeak has no answer
    Estimate,  // keep them as estimated tokens
};

// Caller-supplied pronunciations keyed by lower-case lexicon form.
using PronunciationOverrides = std::unordered_map<std::string, PronunciationList>;

// JSON object {"word": "p h o n e s"} or {"word": ["alt one", "alt two"]};
// every phone must belong to the model.
PronunciationOverrides parse_pronunciation_overrides(const std::string & json, const LanguageModel & model);

// Transcript -> tokens with pronunciations, following the reference: the
// English path (lexicon forms, cut-offs, event tags, phone_map manual
// pronunciations) for models without meta.json "g2p", else the language
// Pronouncer: normalised word keys (MeCab words for Japanese), the lexicon,
// then the language's rules or data (NST lexicon with compound splitting,
// German dictionary, Korean and Ukrainian spelling rules, Japanese readings)
// with units the model lacks moved to the nearest ones it has. Words only
// eSpeak NG (or pykakasi) could pronounce follow `unknown_words`; event tags
// the model has no unit for are always skipped.
Tokenization tokenize_transcript(
    const LanguageModel & model,
    const std::string & text,
    const PronunciationOverrides & overrides = {},
    UnknownWords unknown_words = UnknownWords::Skip);

// Exposed for tests. strip_stress: Russian / Ukrainian stress accents are dropped.
std::string normalize_transcript(const std::string & text, bool strip_stress = false);
std::optional<std::string> word_key(const std::string & raw, bool strip_stress = false);
std::optional<Pronunciation> nst_pronunciation(const LanguageModel & model, const std::string & word);

}  // namespace engine::community_models::nyra_forced_aligner
