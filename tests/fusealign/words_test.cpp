// FuseAlign word handling against the Python reference behaviour (str.split, _is_wordy, _fill_unplaced).
#include "engine/community_models/fusealign/words.h"
#include "test_assert.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fa = engine::community_models::fusealign;

using engine::test::require;
using engine::test::require_eq;

void require_interval(const fa::Interval & actual, double start, double end, const std::string & label) {
    require(std::abs(actual.first - start) < 1e-12 && std::abs(actual.second - end) < 1e-12,
            label + ": expected (" + std::to_string(start) + ", " + std::to_string(end) + "), got (" +
                std::to_string(actual.first) + ", " + std::to_string(actual.second) + ")");
}

bool rejects_utf8(const std::string & text) {
    try {
        fa::check_utf8(text);
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}

void test_split_whitespace() {
    // ASCII runs, tab, newline, NBSP (U+00A0) and the ideographic space (U+3000) all split, as in str.split().
    const auto words = fa::split_whitespace("  one\ttwo\n three\xC2\xA0" "four\xE3\x80\x80" "five ");
    require_eq(words.size(), size_t{5}, "split word count");
    require_eq(words[0], std::string("one"), "first word");
    require_eq(words[3], std::string("four"), "word after NBSP");
    require_eq(words[4], std::string("five"), "word after ideographic space");
    // A zero-width space (U+200B) is not whitespace for Python.
    require_eq(fa::split_whitespace("a\xE2\x80\x8B" "b").size(), size_t{1}, "zero-width space does not split");
    require(fa::split_whitespace(" \t ").empty(), "whitespace-only text has no words");
    require(fa::has_whitespace("a\xE3\x80\x80" "b"), "ideographic space is whitespace");
    require(!fa::has_whitespace("[uh]"), "tag has no whitespace");
}

void test_check_utf8() {
    require(!rejects_utf8("plain ascii \xC3\xA6\xC3\xB8\xC3\xA5 \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x98\x80"), "valid UTF-8");
    require(rejects_utf8("\xC0\x80"), "overlong two-byte form");
    require(rejects_utf8("\xE0\x80\xAF"), "overlong three-byte form");
    require(rejects_utf8("\xED\xA0\x80"), "surrogate");
    require(rejects_utf8("\xF4\x90\x80\x80"), "above U+10FFFF");
    require(rejects_utf8("\xE6\x97"), "truncated sequence");
    require(rejects_utf8("\x80"), "lone continuation byte");
}

void test_is_wordy() {
    require(fa::is_wordy("hello"), "letters");
    require(fa::is_wordy("3"), "digit");
    require(fa::is_wordy("[uh]"), "tag with letters");
    require(fa::is_wordy("s-"), "cut-off word");
    require(fa::is_wordy("\xE6\x97\xA5\xE6\x9C\xAC"), "CJK letters");
    require(fa::is_wordy("\xC2\xBD"), "vulgar fraction is a number (No)");
    require(!fa::is_wordy(","), "comma");
    require(!fa::is_wordy("...!"), "punctuation run");
    require(!fa::is_wordy("\xE2\x80\x94"), "em dash");
    require(!fa::is_wordy("\xE3\x80\x82"), "ideographic full stop");
}

void test_joined_text_bytes() {
    require_eq(fa::joined_text_bytes({}), size_t{0}, "no words");
    require_eq(fa::joined_text_bytes({"ab", "c"}), size_t{4}, "two words and a space");
    require_eq(fa::joined_text_bytes({"\xC3\xA6"}), size_t{2}, "bytes, not code points");
}

void test_fill_unplaced() {
    using Placed = std::optional<fa::Interval>;
    const std::vector<Placed> intervals = {std::nullopt, fa::Interval{1.0, 2.0}, std::nullopt, std::nullopt,
                                           fa::Interval{5.0, 6.0}, std::nullopt};
    const auto filled = fa::fill_unplaced(intervals, 9.0);
    require_eq(filled.size(), size_t{6}, "fill keeps every word");
    require_interval(filled[0], 0.0, 1.0, "leading unplaced word starts at the clip start");
    require_interval(filled[1], 1.0, 2.0, "placed word unchanged");
    require_interval(filled[2], 2.0, 3.5, "first of two words shares the gap");
    require_interval(filled[3], 3.5, 5.0, "last word of a run ends at the next placed start");
    require_interval(filled[5], 6.0, 9.0, "trailing unplaced word ends at the clip end");
    const auto none = fa::fill_unplaced({std::nullopt, std::nullopt, std::nullopt}, 3.0);
    require_interval(none[1], 1.0, 2.0, "nothing placed: the clip is split evenly");
    require(fa::fill_unplaced({}, 1.0).empty(), "no words");
}

}  // namespace

int main() {
    try {
        test_split_whitespace();
        test_check_utf8();
        test_is_wordy();
        test_joined_text_bytes();
        test_fill_unplaced();
        std::cout << "fusealign_words_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "fusealign_words_test: %s\n", error.what());
        return 1;
    }
}
