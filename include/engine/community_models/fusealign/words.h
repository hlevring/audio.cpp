#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

// Model-free FuseAlign word handling (fusealign_hub/aligner.py), unit-testable without a checkpoint.
namespace engine::community_models::fusealign {

using Interval = std::pair<double, double>;  // seconds

// Throws std::invalid_argument if the string is not strict UTF-8 (what Python's decoder accepts).
void check_utf8(const std::string & utf8);

// Python str.split() with no argument: split on runs of Unicode whitespace (str.isspace), drop empty pieces.
std::vector<std::string> split_whitespace(const std::string & utf8);

// True if any code point of the token is Unicode whitespace.
bool has_whitespace(const std::string & utf8);

// fusealign_hub.aligner._is_wordy: any code point whose general category starts with L or N (Unicode 15.0).
// Tokens without one (punctuation, symbols) are not aligned; they become zero-width at the previous token's end.
bool is_wordy(const std::string & utf8);

// Bytes of the words joined by single spaces: the transcript the model reads (excluding its two-token prefix).
size_t joined_text_bytes(const std::vector<std::string> & words);

// fusealign_hub.aligner._fill_unplaced: each run of unplaced words shares the gap between its placed neighbours
// (or the clip edges) in equal parts.
std::vector<Interval> fill_unplaced(const std::vector<std::optional<Interval>> & intervals, double duration);

}  // namespace engine::community_models::fusealign
