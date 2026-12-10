#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

// Read-only "word<TAB>value" table (one entry per line) searched in place:
// the NST and German pronunciation lexicons have up to a million entries, so
// they stay one text buffer plus a sorted line index instead of a hash map.
class WordTable {
public:
    WordTable() = default;
    // Lines without a tab are ignored; for repeated words the first line wins.
    static WordTable from_tsv(std::string text);

    [[nodiscard]] std::optional<std::string_view> find(std::string_view word) const;
    [[nodiscard]] size_t size() const { return entries_.size(); }
    [[nodiscard]] bool empty() const { return entries_.empty(); }

private:
    struct Entry {
        uint32_t begin = 0;
        uint32_t tab = 0;
        uint32_t end = 0;
    };

    [[nodiscard]] std::string_view key(const Entry & e) const;

    std::string text_;
    std::vector<Entry> entries_;
};

}  // namespace engine::community_models::nyra_forced_aligner
