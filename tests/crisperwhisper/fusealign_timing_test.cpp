// CrisperWhisper timing_method=fusealign: aligner tokens, run planning and the finishing pass (no checkpoint).
#include "engine/models/crisperwhisper/model.h"
#include "test_assert.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace cw = engine::models::crisperwhisper;

using engine::test::require;
using engine::test::require_eq;

void require_time(double actual, double expected, const std::string & label) {
    require(std::abs(actual - expected) < 1e-9,
            label + ": expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}

void require_token(const std::string & word, const std::optional<std::string> & expected) {
    const auto token = cw::fusealign_token(word);
    require(token == expected, "token of '" + word + "': expected " + expected.value_or("<none>") + ", got " +
                                   token.value_or("<none>"));
}

void test_tokens() {
    require_token("[UH]", std::string("uh"));
    require_token("[um]", std::string("um"));
    require_token("[breath]", std::nullopt);
    require_token("klip.", std::string("klip"));
    require_token("\xC2\xAB" "Bonjour,\xC2\xBB", std::string("Bonjour"));  // guillemets and comma
    require_token("$5", std::string("5"));
    require_token("C++", std::string("C"));
    require_token("don't", std::string("don't"));
    require_token("s-", std::string("s"));
    require_token("\xE6\x97\xA5\xE6\x9C\xAC\xE3\x80\x82", std::string("\xE6\x97\xA5\xE6\x9C\xAC"));  // ideographic stop
    require_token("...", std::nullopt);
    require_token("\xE2\x80\x94", std::nullopt);  // em dash
    require_token("\xC0\x80", std::nullopt);      // invalid UTF-8
}

std::vector<cw::CrisperWhisperWord> sample_words() {
    return {
        {"[breath]", 0.0, 0.1},  // no token: goes with the first run
        {"Hello,", 0.5, 0.9},
        {"world", 1.0, 1.4},
        {"again.", 3.0, 3.4},
        {"[UH]", 3.5, 3.6},
        {"more", 6.0, 6.5},  // the widest gap in the second half of the first window is before this word
        {"words", 6.6, 7.0},
    };
}

std::vector<std::optional<std::string>> tokens_of(const std::vector<cw::CrisperWhisperWord> & words) {
    std::vector<std::optional<std::string>> tokens;
    for (const auto & word : words) {
        tokens.push_back(cw::fusealign_token(word.text));
    }
    return tokens;
}

void test_plan_by_time() {
    const auto words = sample_words();
    const auto segments = cw::plan_fusealign_segments(words, tokens_of(words), 8.0, 5.0, 1000);
    require_eq(segments.size(), size_t{2}, "two runs");
    require_eq(segments[0].first, size_t{0}, "first run starts with the untokened word");
    require_eq(segments[0].count, size_t{5}, "first run ends before the widest late gap");
    require_eq(segments[0].context_first, segments[0].first, "no context words");
    require_eq(segments[0].context_count, segments[0].count, "context is the run");
    require_time(segments[0].start, 0.25, "slice reaches half the gap before the first token");
    require_time(segments[0].end, 4.6, "slice reaches at most 1 s into the next gap");
    require_eq(segments[1].first, size_t{5}, "second run");
    require_eq(segments[1].count, size_t{2}, "second run words");
    require_time(segments[1].start, 5.0, "second slice start");
    require_time(segments[1].end, 7.5, "second slice ends half way to the input end");
}

void test_plan_by_bytes() {
    const auto words = sample_words();
    const auto tokens = tokens_of(words);
    const auto segments = cw::plan_fusealign_segments(words, tokens, 8.0, 100.0, 8);
    require_eq(segments.size(), size_t{5}, "runs of at most 8 token bytes");
    size_t covered = 0;
    for (const auto & segment : segments) {
        require_eq(segment.first, covered, "runs are contiguous");
        covered += segment.count;
        size_t bytes = 0;
        size_t count = 0;
        for (size_t w = segment.first; w < segment.first + segment.count; ++w) {
            if (tokens[w]) {
                bytes += tokens[w]->size();
                ++count;
            }
        }
        require(count == 0 || bytes + count - 1 <= 8, "run within the byte limit");
    }
    require_eq(covered, words.size(), "runs cover every word");
}

void test_plan_untimed_and_empty() {
    std::vector<cw::CrisperWhisperWord> words = {{"one", 0.2, 0.4}, {"two"}, {"three", 0.6, 0.9}};
    const auto segments = cw::plan_fusealign_segments(words, tokens_of(words), 2.0, 25.0, 1000);
    require_eq(segments.size(), size_t{1}, "short input is one run");
    require_time(segments[0].start, 0.1, "slice start");
    require_time(segments[0].end, 1.45, "slice end");
    const std::vector<cw::CrisperWhisperWord> tags = {{"[breath]", 0.0, 0.2}, {"...", 0.3, 0.4}};
    const auto none = cw::plan_fusealign_segments(tags, tokens_of(tags), 1.0, 25.0, 1000);
    require_eq(none.size(), size_t{1}, "no tokens: one run of every word");
    require_eq(none[0].count, size_t{2}, "the run holds every word");
}

void test_finish() {
    std::vector<cw::CrisperWhisperTimedWord> words(6);
    words[0] = {"so", 0.0, 1.0};
    words[0].forced = true;
    words[1] = {"[breath]", 1.0, 1.02};  // room until the next aligned word: 1.0-1.1
    words[2] = {"well", 1.1, 2.0};
    words[2].forced = true;
    words[3] = {"[breath]", 2.0, 2.0};   // gets 150 ms
    words[4] = {"then", 3.0, 4.0};
    words[4].forced = true;
    words[5] = {"x", 3.9, 4.1};          // starts no earlier than the previous word ends
    cw::finish_fusealign_timing(words, 5.0);
    require_time(words[1].start, 1.0, "tag start");
    require_time(words[1].end, 1.1, "tag ends at the next aligned word");
    require_time(words[3].start, 2.0, "tag start");
    require_time(words[3].end, 2.15, "tag gets 150 ms");
    require_time(words[5].start, 4.0, "ordered start");
    require_time(words[5].end, 4.1, "end kept");
}

}  // namespace

int main() {
    try {
        test_tokens();
        test_plan_by_time();
        test_plan_by_bytes();
        test_plan_untimed_and_empty();
        test_finish();
        std::cout << "crisperwhisper_fusealign_timing_test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "crisperwhisper_fusealign_timing_test: %s\n", error.what());
        return 1;
    }
}
