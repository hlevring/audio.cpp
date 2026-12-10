#include "engine/community_models/nyra_forced_aligner/mecab.h"

#include <stdexcept>

namespace engine::community_models::nyra_forced_aligner {

namespace {

constexpr uint32_t kTypeMask = 0x3FFFF;

struct CharInfo {
    uint32_t type = 0;
    uint32_t default_type = 0;
    uint32_t length = 0;
    bool group = false;
    bool invoke = false;
};

CharInfo unpack(uint32_t info) {
    return CharInfo{info & kTypeMask, (info >> 18) & 0xFF, (info >> 26) & 0xF, ((info >> 30) & 1) != 0,
                    ((info >> 31) & 1) != 0};
}

struct Node {
    int32_t begin = 0;    // byte where the lookup started (before skipped spaces)
    int32_t length = 0;   // surface bytes
    int32_t rlength = 0;  // surface bytes plus the skipped spaces
    const MecabEntry * entry = nullptr;
    int64_t cost = 0;
    int32_t prev = -1;
};

class Lattice {
public:
    Lattice(const MecabDictionary & dic, const std::string & text)
        : dic_(dic), bytes_(reinterpret_cast<const unsigned char *>(text.data())),
          size_(static_cast<int32_t>(text.size())) {
        space_type_ = info_at(0x20);
    }

    std::vector<MecabWord> parse() {
        std::vector<std::vector<int32_t>> ends(static_cast<size_t>(size_) + 1);
        static const MecabEntry bos_entry{};
        nodes_.push_back(Node{0, 0, 0, &bos_entry, 0, -1});
        ends[0].push_back(0);
        for (int32_t pos = 0; pos < size_; ++pos) {
            if (ends[static_cast<size_t>(pos)].empty()) {
                continue;
            }
            for (const int32_t r : lookup(pos)) {
                Node & right = nodes_[static_cast<size_t>(r)];
                const auto & lefts = ends[static_cast<size_t>(pos)];
                int32_t best = -1;
                int64_t best_cost = 0;
                for (auto it = lefts.rbegin(); it != lefts.rend(); ++it) {
                    const Node & left = nodes_[static_cast<size_t>(*it)];
                    const int64_t cost = left.cost + connection(left.entry->right_id, right.entry->left_id) +
                                         right.entry->cost;
                    if (best < 0 || cost < best_cost) {
                        best = *it;
                        best_cost = cost;
                    }
                }
                right.cost = best_cost;
                right.prev = best;
                ends[static_cast<size_t>(pos + right.rlength)].push_back(r);
            }
        }
        int32_t last = size_;
        while (last > 0 && ends[static_cast<size_t>(last)].empty()) {
            --last;
        }
        int32_t eos_prev = -1;
        int64_t eos_cost = 0;
        const auto & lefts = ends[static_cast<size_t>(last)];
        for (auto it = lefts.rbegin(); it != lefts.rend(); ++it) {
            const Node & left = nodes_[static_cast<size_t>(*it)];
            const int64_t cost = left.cost + connection(left.entry->right_id, 0);
            if (eos_prev < 0 || cost < eos_cost) {
                eos_prev = *it;
                eos_cost = cost;
            }
        }
        std::vector<MecabWord> out;
        for (int32_t n = eos_prev; n > 0; n = nodes_[static_cast<size_t>(n)].prev) {
            const Node & node = nodes_[static_cast<size_t>(n)];
            const int32_t start = node.begin + node.rlength - node.length;
            MecabWord word;
            word.surface.assign(reinterpret_cast<const char *>(bytes_ + start), static_cast<size_t>(node.length));
            if (node.entry->pron >= 0) {
                word.pron = dic_.prons.at(static_cast<size_t>(node.entry->pron));
            }
            word.pos = node.entry->pos;
            out.push_back(std::move(word));
        }
        return {out.rbegin(), out.rend()};
    }

private:
    int64_t connection(int32_t right_id, int32_t left_id) const {
        const size_t index = static_cast<size_t>(right_id) + static_cast<size_t>(dic_.left_size) * static_cast<size_t>(left_id);
        if (index >= dic_.matrix.size()) {
            throw std::runtime_error("nyra forced aligner MeCab connection id out of range");
        }
        return dic_.matrix[index];
    }

    uint32_t info_at(uint32_t code) const {
        return code < dic_.char_info.size() ? dic_.char_info[code] : 0;
    }

    // MeCab utf8_to_ucs2: code points above the BMP read as 0.
    uint32_t char_at(int32_t i, int32_t & mblen) const {
        const unsigned char c = bytes_[i];
        const int32_t n = size_ - i;
        uint32_t code = 0;
        if (c < 0x80) {
            code = c, mblen = 1;
        } else if ((c & 0xE0) == 0xC0 && n >= 2) {
            code = ((c & 0x1Fu) << 6) | (bytes_[i + 1] & 0x3Fu), mblen = 2;
        } else if ((c & 0xF0) == 0xE0 && n >= 3) {
            code = ((c & 0x0Fu) << 12) | ((bytes_[i + 1] & 0x3Fu) << 6) | (bytes_[i + 2] & 0x3Fu), mblen = 3;
        } else if ((c & 0xF8) == 0xF0 && n >= 4) {
            mblen = 4;
        } else if ((c & 0xFC) == 0xF8 && n >= 5) {
            mblen = 5;
        } else if ((c & 0xFE) == 0xFC && n >= 6) {
            mblen = 6;
        } else {
            mblen = 1;
        }
        return info_at(code);
    }

    // Darts 0.32 commonPrefixSearch: (value, key length) per dictionary key
    // that is a prefix of bytes [begin, size).
    template <typename Fn>
    void prefix_search(int32_t begin, Fn && fn) const {
        const auto & da = dic_.darts;
        const int64_t units = static_cast<int64_t>(da.size() / 2);
        const auto base = [&](int64_t p) { return da[static_cast<size_t>(2 * p)]; };
        const auto check = [&](int64_t p) { return static_cast<uint32_t>(da[static_cast<size_t>(2 * p + 1)]); };
        int64_t b = base(0);
        for (int32_t i = begin; i < size_; ++i) {
            if (b < 0 || b >= units) {
                return;
            }
            const int32_t n = base(b);
            if (static_cast<uint32_t>(b) == check(b) && n < 0) {
                fn(-n - 1, i - begin);
            }
            const int64_t p = b + bytes_[i] + 1;
            if (p < units && static_cast<uint32_t>(b) == check(p)) {
                b = base(p);
            } else {
                return;
            }
        }
        if (b >= 0 && b < units) {
            const int32_t n = base(b);
            if (static_cast<uint32_t>(b) == check(b) && n < 0) {
                fn(-n - 1, size_ - begin);
            }
        }
    }

    // Nodes starting at byte `begin`, in MeCab's begin-node order.
    std::vector<int32_t> lookup(int32_t begin) {
        std::vector<int32_t> created;
        const auto add = [&](const MecabEntry & entry, int32_t length, int32_t rlength) {
            created.push_back(static_cast<int32_t>(nodes_.size()));
            nodes_.push_back(Node{begin, length, rlength, &entry, 0, -1});
        };
        int32_t begin2 = begin;
        int32_t mblen = 0;
        bool found = false;
        uint32_t cinfo_raw = 0;
        while (begin2 < size_) {
            const uint32_t info = char_at(begin2, mblen);
            if (((info & kTypeMask) & (space_type_ & kTypeMask)) == 0) {
                cinfo_raw = info;
                found = true;
                break;
            }
            begin2 += mblen;
        }
        if (begin2 >= size_ || !found) {
            return {};
        }
        prefix_search(begin2, [&](int32_t value, int32_t length) {
            const int32_t first = value >> 8;
            const int32_t count = value & 0xFF;
            for (int32_t j = 0; j < count; ++j) {
                add(dic_.entries.at(static_cast<size_t>(first + j)), length, length + begin2 - begin);
            }
        });
        const CharInfo ci = unpack(cinfo_raw);
        if (!created.empty() && !ci.invoke) {
            return {created.rbegin(), created.rend()};
        }
        int32_t first_len = 0;
        (void)char_at(begin2, first_len);
        int32_t begin3 = begin2 + first_len;
        int32_t group_begin3 = -1;
        const auto add_unknown = [&](int32_t stop) {
            if (ci.default_type >= dic_.categories.size()) {
                return;
            }
            const auto & category = dic_.categories[ci.default_type];
            for (int32_t k = 0; k < category.unknown_count; ++k) {
                add(dic_.unknown.at(static_cast<size_t>(category.unknown_begin + k)), stop - begin2, stop - begin);
            }
        };
        if (ci.group) {
            int32_t stop = begin3;
            int32_t clen = 0;
            while (stop < size_) {
                int32_t len = 0;
                if (((char_at(stop, len) & kTypeMask) & ci.type) == 0) {
                    break;
                }
                stop += len;
                ++clen;
            }
            if (clen <= dic_.max_grouping_size) {
                add_unknown(stop);
            }
            group_begin3 = stop;
        }
        for (uint32_t k = 1; k <= ci.length; ++k) {
            if (begin3 > size_) {
                break;
            }
            if (begin3 == group_begin3) {
                continue;
            }
            add_unknown(begin3);
            if (begin3 >= size_) {
                break;
            }
            int32_t len = 0;
            if (((char_at(begin3, len) & kTypeMask) & ci.type) == 0) {
                break;
            }
            begin3 += len;
        }
        if (created.empty()) {
            add_unknown(begin2 + first_len);
        }
        return {created.rbegin(), created.rend()};
    }

    const MecabDictionary & dic_;
    const unsigned char * bytes_;
    int32_t size_;
    uint32_t space_type_ = 0;
    std::vector<Node> nodes_;
};

}  // namespace

std::vector<MecabWord> mecab_tokenize(const MecabDictionary & dictionary, const std::string & text) {
    if (text.empty()) {
        return {};
    }
    return Lattice(dictionary, text).parse();
}

}  // namespace engine::community_models::nyra_forced_aligner
