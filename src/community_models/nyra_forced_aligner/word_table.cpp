#include "engine/community_models/nyra_forced_aligner/word_table.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace engine::community_models::nyra_forced_aligner {

WordTable WordTable::from_tsv(std::string text) {
    if (text.size() >= std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("nyra forced aligner word table exceeds 4 GiB");
    }
    WordTable table;
    table.text_ = std::move(text);
    const std::string & s = table.text_;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find('\n', start);
        if (end == std::string::npos) {
            end = s.size();
        }
        size_t stop = end;
        if (stop > start && s[stop - 1] == '\r') {
            --stop;
        }
        const size_t tab = s.find('\t', start);
        if (tab != std::string::npos && tab < stop) {
            table.entries_.push_back(
                Entry{static_cast<uint32_t>(start), static_cast<uint32_t>(tab), static_cast<uint32_t>(stop)});
        }
        start = end + 1;
    }
    const auto less = [&](const Entry & a, const Entry & b) { return table.key(a) < table.key(b); };
    if (!std::is_sorted(table.entries_.begin(), table.entries_.end(), less)) {
        std::stable_sort(table.entries_.begin(), table.entries_.end(), less);
    }
    return table;
}

std::string_view WordTable::key(const Entry & e) const {
    return std::string_view(text_).substr(e.begin, e.tab - e.begin);
}

std::optional<std::string_view> WordTable::find(std::string_view word) const {
    const auto it = std::lower_bound(entries_.begin(), entries_.end(), word,
                                     [&](const Entry & e, std::string_view w) { return key(e) < w; });
    if (it == entries_.end() || key(*it) != word) {
        return std::nullopt;
    }
    return std::string_view(text_).substr(it->tab + 1, it->end - it->tab - 1);
}

}  // namespace engine::community_models::nyra_forced_aligner
