#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cw = engine::models::crisperwhisper;
using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

namespace {

cw::CrisperWhisperAlignedPiece piece(const std::string & text, double start, double end, float confidence,
    const std::string & kind = "word", bool estimated = false) {
    cw::CrisperWhisperAlignedPiece out;
    out.text = text;
    out.start = start;
    out.end = end;
    out.confidence = confidence;
    out.kind = kind;
    out.estimated = estimated;
    out.phones = {{"p", start, end}};
    return out;
}

void require_span(const cw::CrisperWhisperTimedWord & word, double start, double end, const std::string & label) {
    require_close(static_cast<float>(word.start), static_cast<float>(start), 1.0e-6F, label + " start");
    require_close(static_cast<float>(word.end), static_cast<float>(end), 1.0e-6F, label + " end");
}

void test_retime() {
    const std::vector<cw::CrisperWhisperWord> words = {
        {"so", 0.0, 0.3},
        {"[UM]", 0.3, 0.6},
        {"--", 0.5, 0.8},  // no pronunciation: no aligner output
        {"went", 0.7, 1.0},
        {"New York", 1.0, 1.5},
        {"?!", -1.0, -1.0},  // no attention timing either
    };
    const std::vector<cw::CrisperWhisperAlignedPiece> aligned = {
        piece("so", 0.05, 0.25, 0.9F),
        piece("[UM]", 0.3, 0.55, 0.8F, "filler"),
        piece("went", 0.75, 0.95, 0.7F),
        piece("New", 1.0, 1.2, 0.6F),
        piece("York", 1.2, 1.4, 0.0F, "word", true),
    };
    const auto timed = cw::retime_words(words, aligned);
    require_eq(timed.size(), words.size(), "one output word per input word");
    require(timed[0].forced && timed[1].forced && timed[3].forced && timed[4].forced, "aligned words are forced");
    require_span(timed[0], 0.05, 0.25, "so");
    require_eq(timed[1].kind, std::string("filler"), "filler kind");
    require(!timed[2].forced, "unaligned word keeps attention timing");
    require_span(timed[2], 0.55, 0.75, "unaligned word clamped between its neighbours");
    require_span(timed[4], 1.0, 1.4, "two-piece word spans its pieces");
    require_close(timed[4].confidence, 0.0F, 1.0e-6F, "two-piece word takes the lowest confidence");
    require(timed[4].estimated, "estimated piece marks the word");
    require_eq(timed[4].phones.size(), size_t{2}, "phones of both pieces");
    require(!timed[5].forced, "untimed word without aligner output");
    require_span(timed[5], 1.4, 1.4, "untimed word placed after its left neighbour");
}

void test_unicode_whitespace() {
    const std::vector<cw::CrisperWhisperWord> words = {{"a\xC2\xA0" "b", 0.0, 1.0}};
    const auto timed = cw::retime_words(words, {piece("a", 0.1, 0.2, 1.0F), piece("b", 0.3, 0.4, 1.0F)});
    require_span(timed[0], 0.1, 0.4, "no-break space splits pieces as the aligner does");
}

void test_japanese_words_inside_pieces() {
    const std::vector<cw::CrisperWhisperWord> words = {
        {"今日は", 0.0, 0.5},
        {"送-", 0.5, 0.7},
        {"送ります。", 0.7, 1.2},
        {"説明します", 1.2, 1.8},
        {"説明", 1.8, 2.2},
    };
    const std::vector<cw::CrisperWhisperAlignedPiece> aligned = {
        piece("今日", 0.0, 0.2, 0.9F),
        piece("は", 0.2, 0.3, 0.8F),
        piece("送*", 0.5, 0.6, 0.7F, "cutoff"),
        piece("送り", 0.7, 0.9, 0.9F),
        piece("ます", 0.9, 1.1, 0.9F),
        piece("説明", 1.2, 1.5, 0.9F),
        piece("し", 1.5, 1.6, 0.9F),
        piece("ます", 1.6, 1.8, 0.6F),
        piece("説明", 1.8, 2.1, 0.9F),
    };
    const auto timed = cw::retime_words(words, aligned, true);
    require_span(timed[0], 0.0, 0.3, "MeCab words inside one piece");
    require_eq(timed[0].phones.size(), size_t{2}, "phones of both MeCab words");
    require_span(timed[1], 0.5, 0.6, "cut-off fragment");
    require_eq(timed[1].kind, std::string("cutoff"), "cut-off kind");
    require_span(timed[2], 0.7, 1.1, "punctuation left at the end of a piece");
    require_span(timed[3], 1.2, 1.8, "a later piece equal to a MeCab word does not take it");
    require_close(timed[3].confidence, 0.6F, 1.0e-6F, "lowest confidence of the MeCab words");
    require_span(timed[4], 1.8, 2.1, "repeated word in its own piece");

    bool threw = false;
    try {
        (void) cw::retime_words(words, aligned);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "without words_inside_pieces MeCab words must equal whole pieces");
}

void test_mismatch_throws() {
    const std::vector<cw::CrisperWhisperWord> words = {{"one", 0.0, 0.5}, {"two", 0.5, 1.0}};
    bool threw = false;
    try {
        (void) cw::retime_words(words, {piece("two", 0.5, 1.0, 1.0F), piece("one", 0.0, 0.5, 1.0F)});
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "pieces out of transcript order are rejected");
    threw = false;
    try {
        (void) cw::retime_words(words, {piece("two", 0.5, 1.0, 1.0F), piece("one", 0.0, 0.5, 1.0F)}, true);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "words inside pieces are matched in transcript order too");
}

void test_no_aligner_output() {
    const std::vector<cw::CrisperWhisperWord> words = {{"one", 0.2, 0.5}, {"two", 0.4, 0.9}};
    const auto timed = cw::retime_words(words, {});
    require_span(timed[0], 0.2, 0.5, "first attention word");
    require_span(timed[1], 0.5, 0.9, "attention words run forward");
}

}  // namespace

int main() {
    try {
        test_retime();
        test_unicode_whitespace();
        test_japanese_words_inside_pieces();
        test_mismatch_throws();
        test_no_aligner_output();
        std::cout << "crisperwhisper forced alignment tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
