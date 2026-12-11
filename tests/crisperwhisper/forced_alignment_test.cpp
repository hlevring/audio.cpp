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

void test_japanese_latin_words_come_back_lower_case() {
    const std::vector<cw::CrisperWhisperWord> words = {
        {"C", 0.0, 0.2}, {"amb", 0.2, 0.4}, {"it", 0.4, 0.6}, {"は", 0.6, 0.8}, {"[sniff]", 0.8, 1.0}};
    const std::vector<cw::CrisperWhisperAlignedPiece> aligned = {
        piece("c", 0.05, 0.15, 0.9F),
        piece("amb", 0.2, 0.35, 0.8F),
        piece("it", 0.4, 0.55, 0.7F),
        piece("は", 0.6, 0.75, 0.9F),
        piece("[sniff]", 0.8, 0.95, 0.5F, "sound"),
    };
    const auto timed = cw::retime_words(words, aligned, true);
    require(timed[0].forced && timed[4].forced, "Latin letters and tags are matched through their keys");
    require_span(timed[0], 0.05, 0.15, "upper-case transcript letter");
    require_span(timed[4], 0.8, 0.95, "event tag");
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

// One word per second, 0.875 s long, so every pause is exactly 0.125 s with its middle at i + 0.9375.
std::vector<cw::CrisperWhisperWord> steady_words(size_t count) {
    std::vector<cw::CrisperWhisperWord> words;
    for (size_t i = 0; i < count; ++i) {
        words.push_back({"w" + std::to_string(i), static_cast<double>(i), static_cast<double>(i) + 0.875});
    }
    return words;
}

void require_segment(const cw::CrisperWhisperAlignmentSegment & segment, size_t first, size_t count,
    size_t context_first, size_t context_count, double start, double end, const std::string & label) {
    require_eq(segment.first, first, label + " first word");
    require_eq(segment.count, count, label + " word count");
    require_eq(segment.context_first, context_first, label + " first context word");
    require_eq(segment.context_count, context_count, label + " context word count");
    require_close(static_cast<float>(segment.start), static_cast<float>(start), 1.0e-5F, label + " start");
    require_close(static_cast<float>(segment.end), static_cast<float>(end), 1.0e-5F, label + " end");
}

void test_short_input_is_one_segment() {
    const auto words = steady_words(90);
    const auto one = cw::plan_alignment_segments(words, 90.0, 60.0);
    require_eq(one.size(), size_t{1}, "input of 1.5 x the target stays whole");
    require_segment(one[0], 0, 90, 0, 90, 0.0, 90.0, "whole input");
    const auto off = cw::plan_alignment_segments(steady_words(500), 500.0, 0.0);
    require_eq(off.size(), size_t{1}, "target 0 aligns the whole input");
    require_segment(off[0], 0, 500, 0, 500, 0.0, 500.0, "target 0");
    require_eq(cw::plan_alignment_segments({}, 500.0, 60.0).size(), size_t{1}, "no words: one empty segment");
}

void test_cuts_at_widest_pause() {
    auto words = steady_words(200);
    words[49].end = 49.4;  // 0.6 s pause, middle 49.7
    words[80].end = 80.2;  // 0.8 s pause 80.2..81.0, middle 80.6
    const auto segments = cw::plan_alignment_segments(words, 200.0, 60.0);
    require_eq(segments.size(), size_t{3}, "three segments");
    // Runs: cut at the widest pause in 30..90 s, then at the first of equal pauses from 110.6 s.
    // Slice edges: the pause nearest 10 s past the far side of each cut pause, or the input edge.
    require_segment(segments[0], 0, 81, 0, 92, 0.0, 91.9375, "first run, context to 91.94 s");
    require_segment(segments[1], 81, 30, 70, 52, 69.9375, 121.9375, "middle run, context on both sides");
    require_segment(segments[2], 111, 89, 100, 100, 99.9375, 200.0, "last run, context from 99.94 s");

    words[81].start = words[81].end = -1.0;  // no attention timing: neither pause next to it is cut
    const auto untimed = cw::plan_alignment_segments(words, 200.0, 60.0);
    require_segment(untimed[0], 0, 50, 0, 61, 0.0, 60.9375, "next widest pause between timed words");
}

void test_no_pause_in_range() {
    const std::vector<cw::CrisperWhisperWord> words = {{"a", 0.0, 1.0}, {"b", 1.0, 95.0}, {"c", 95.0, 96.0}};
    const auto segments = cw::plan_alignment_segments(words, 200.0, 60.0);
    require_eq(segments.size(), size_t{2}, "two segments");
    require_segment(segments[0], 0, 2, 0, 3, 0.0, 200.0, "first pause past 1.5 x target, no pause for context");
    require_segment(segments[1], 2, 1, 1, 2, 1.0, 200.0, "context back to the nearest pause beyond 10 s");
}

cw::CrisperWhisperTimedWord forced(const std::string & text, double start, double end) {
    cw::CrisperWhisperTimedWord out;
    out.text = text;
    out.start = start;
    out.end = end;
    out.forced = true;
    return out;
}

void test_merge_keeps_own_words() {
    const std::vector<cw::CrisperWhisperWord> words = {
        {"a", 0.0, 1.0}, {"b", 1.0, 2.0}, {"c", 2.0, 3.0}, {"d", 3.0, 4.0}, {"e", 4.0, 5.0}, {"f", 5.0, 6.0}};
    std::vector<cw::CrisperWhisperAlignmentSegment> segments(3);
    segments[0] = {0, 2, 0, 3, 0.0, 2.5};
    segments[1] = {2, 2, 1, 4, 0.5, 4.5};
    segments[2] = {4, 2, 3, 3, 3.5, 6.0};
    std::vector<std::optional<std::vector<cw::CrisperWhisperTimedWord>>> aligned(3);
    aligned[0] = std::vector{forced("a", 0.1, 0.9), forced("b", 1.1, 2.05), forced("c", 9.0, 9.0)};
    aligned[2] = std::vector{forced("d", 9.0, 9.0), forced("e", 4.2, 4.8), forced("f", 5.1, 5.9)};
    const auto merged = cw::merge_aligned_segments(words, segments, aligned);
    require_span(merged[0], 0.1, 0.9, "own word of the first segment");
    require_span(merged[1], 1.1, 2.05, "context timings of other segments are dropped");
    require(!merged[2].forced && !merged[3].forced, "a failed segment keeps attention timings");
    require_span(merged[2], 2.05, 3.0, "attention word clamped after its aligned neighbour");
    require_span(merged[3], 3.0, 4.0, "attention word before the next aligned word");
    require_span(merged[4], 4.2, 4.8, "own word of the last segment");

    aligned[1] = std::vector{forced("b", 1.0, 1.5), forced("c", 2.0, 2.6), forced("d", 3.0, 3.5),
                             forced("e", 9.0, 9.0)};
    const auto ordered = cw::merge_aligned_segments(words, segments, aligned);
    require_span(ordered[2], 2.05, 2.6, "an aligned word starts no earlier than the previous one ends");
    require_span(ordered[3], 3.0, 3.5, "second own word of the middle segment");

    aligned[1]->pop_back();
    bool threw = false;
    try {
        (void) cw::merge_aligned_segments(words, segments, aligned);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "a segment result must cover its context words");
}

}  // namespace

int main() {
    try {
        test_retime();
        test_unicode_whitespace();
        test_japanese_words_inside_pieces();
        test_japanese_latin_words_come_back_lower_case();
        test_mismatch_throws();
        test_no_aligner_output();
        test_short_input_is_one_segment();
        test_cuts_at_widest_pause();
        test_no_pause_in_range();
        test_merge_keeps_own_words();
        std::cout << "crisperwhisper forced alignment tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
