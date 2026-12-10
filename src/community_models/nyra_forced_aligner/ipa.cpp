#include "engine/community_models/nyra_forced_aligner/ipa.h"

#include "unicode.h"

#include <cmath>
#include <cstdint>
#include <map>
#include <optional>

namespace engine::community_models::nyra_forced_aligner {

namespace {

using unicode::CodePoints;

enum Manner { Stop, Affricate, Fricative, Glide, Rhotic, Lateral, Nasal };
enum Place { Labial, Dental, Coronal, Postalveolar, Palatal, Dorsal, Glottal };
enum Mod : uint32_t {
    Long = 1U << 0,
    Nasalised = 1U << 1,
    Palatalised = 1U << 2,
    Aspirated = 1U << 3,
    Tense = 1U << 4,
    Diphthong = 1U << 5,
    Syllabic = 1U << 6,
};
constexpr uint32_t kDistanceMods = Long | Nasalised | Palatalised | Aspirated | Tense | Diphthong;

constexpr double kManner[] = {0.0, 0.5, 1.0, 1.75, 2.5, 3.75, 4.5};
constexpr double kPlace[] = {0.0, 0.7, 1.0, 2.0, 3.0, 4.0, 5.0};

struct Vowel {
    int height;    // close 0, mid 1, open 2
    int backness;  // front 0, central 1, back 2
    bool rounded;
};

struct Consonant {
    Manner manner;
    Place place;
    bool voiced;
};

struct Features {
    bool vowel = false;
    Vowel v{};
    Consonant c{};
    uint32_t mods = 0;
};

const std::map<char32_t, Vowel> & vowels() {
    static const std::map<char32_t, Vowel> table = {
        {U'i', {0, 0, false}}, {U'y', {0, 0, true}}, {U'ɨ', {0, 1, false}}, {U'ʉ', {0, 1, true}},
        {U'ɯ', {0, 2, false}}, {U'u', {0, 2, true}}, {U'ɪ', {0, 0, false}}, {U'ʏ', {0, 0, true}},
        {U'ʊ', {0, 2, true}}, {U'e', {1, 0, false}}, {U'ø', {1, 0, true}}, {U'ɘ', {1, 1, false}},
        {U'ɵ', {1, 1, true}}, {U'ɤ', {1, 2, false}}, {U'o', {1, 2, true}}, {U'ə', {1, 1, false}},
        {U'ɛ', {1, 0, false}}, {U'œ', {1, 0, true}}, {U'ɜ', {1, 1, false}}, {U'ʌ', {1, 2, false}},
        {U'ɔ', {1, 2, true}}, {U'æ', {2, 0, false}}, {U'ɐ', {2, 1, false}}, {U'a', {2, 0, false}},
        {U'ɶ', {2, 0, true}}, {U'ɑ', {2, 2, false}}, {U'ɒ', {2, 2, true}},
    };
    return table;
}

const std::map<char32_t, Consonant> & consonants() {
    static const std::map<char32_t, Consonant> table = {
        {U'p', {Stop, Labial, false}}, {U'b', {Stop, Labial, true}}, {U't', {Stop, Coronal, false}},
        {U'd', {Stop, Coronal, true}}, {U'ʈ', {Stop, Coronal, false}}, {U'ɖ', {Stop, Coronal, true}},
        {U'c', {Stop, Palatal, false}}, {U'ɟ', {Stop, Palatal, true}}, {U'k', {Stop, Dorsal, false}},
        {U'ɡ', {Stop, Dorsal, true}}, {U'g', {Stop, Dorsal, true}}, {U'q', {Stop, Dorsal, false}},
        {U'ʔ', {Stop, Glottal, false}},
        {U'm', {Nasal, Labial, true}}, {U'ɱ', {Nasal, Labial, true}}, {U'n', {Nasal, Coronal, true}},
        {U'ɳ', {Nasal, Coronal, true}}, {U'ɲ', {Nasal, Palatal, true}}, {U'ŋ', {Nasal, Dorsal, true}},
        {U'ɴ', {Nasal, Dorsal, true}},
        {U'r', {Rhotic, Coronal, true}}, {U'ɾ', {Rhotic, Coronal, true}}, {U'ɹ', {Rhotic, Coronal, true}},
        {U'ʀ', {Rhotic, Dorsal, true}}, {U'ʁ', {Rhotic, Dorsal, true}},
        {U'ɸ', {Fricative, Labial, false}}, {U'β', {Fricative, Labial, true}}, {U'f', {Fricative, Labial, false}},
        {U'v', {Fricative, Labial, true}}, {U'θ', {Fricative, Dental, false}}, {U'ð', {Fricative, Dental, true}},
        {U's', {Fricative, Coronal, false}}, {U'z', {Fricative, Coronal, true}},
        {U'ʃ', {Fricative, Postalveolar, false}}, {U'ʒ', {Fricative, Postalveolar, true}},
        {U'ʂ', {Fricative, Postalveolar, false}}, {U'ʐ', {Fricative, Postalveolar, true}},
        {U'ɕ', {Fricative, Palatal, false}}, {U'ʑ', {Fricative, Palatal, true}},
        {U'ç', {Fricative, Palatal, false}}, {U'ʝ', {Fricative, Palatal, true}},
        {U'x', {Fricative, Dorsal, false}}, {U'ɣ', {Fricative, Dorsal, true}}, {U'χ', {Fricative, Dorsal, false}},
        {U'ɧ', {Fricative, Postalveolar, false}}, {U'h', {Fricative, Glottal, false}},
        {U'ɦ', {Fricative, Glottal, true}},
        {U'ʋ', {Glide, Labial, true}}, {U'w', {Glide, Labial, true}}, {U'ɥ', {Glide, Palatal, true}},
        {U'j', {Glide, Palatal, true}}, {U'ɰ', {Glide, Dorsal, true}},
        {U'l', {Lateral, Coronal, true}}, {U'ɫ', {Lateral, Coronal, true}}, {U'ɭ', {Lateral, Coronal, true}},
        {U'ʎ', {Lateral, Palatal, true}}, {U'ɬ', {Lateral, Coronal, false}},
    };
    return table;
}

// MODIFIERS: code point -> feature bit (0: a modifier without a feature).
const std::map<char32_t, uint32_t> & modifiers() {
    static const std::map<char32_t, uint32_t> table = {
        {U'ː', Long}, {U':', Long}, {0x0303, Nasalised}, {U'ʲ', Palatalised}, {U'ʰ', Aspirated},
        {0x032F, 0}, {0x0329, Syllabic}, {0x032A, 0}, {0x1D5D, 0}, {0x0348, Tense},
    };
    return table;
}

CodePoints expand_precomposed(const std::string & unit) {
    static const std::map<char32_t, CodePoints> precomposed = {
        {U'ã', U"a\u0303"}, {U'ẽ', U"e\u0303"}, {U'ĩ', U"i\u0303"},
        {U'õ', U"o\u0303"}, {U'ũ', U"u\u0303"}, {U'ỹ', U"y\u0303"},
    };
    CodePoints out;
    for (const char32_t cp : unicode::decode(unit)) {
        const auto it = precomposed.find(cp);
        if (it != precomposed.end()) {
            out += it->second;
        } else {
            out.push_back(cp);
        }
    }
    return out;
}

std::optional<Features> features(const std::string & unit) {
    const CodePoints u = expand_precomposed(unit);
    Features f;
    CodePoints base;
    for (const char32_t cp : u) {
        const auto mod = modifiers().find(cp);
        if (mod != modifiers().end()) {
            f.mods |= mod->second;
        } else {
            base.push_back(cp);
        }
    }
    if (!u.empty() && u.back() == U'h' && base.size() > 1 && consonants().count(base.front()) != 0) {
        base.pop_back();
        f.mods |= Aspirated;
    }
    if (base.empty()) {
        return std::nullopt;
    }
    const auto all_in = [&](const auto & table) {
        for (const char32_t cp : base) {
            if (table.count(cp) == 0) {
                return false;
            }
        }
        return true;
    };
    if (all_in(vowels())) {
        f.vowel = true;
        f.v = vowels().at(base.front());
        if (base.size() > 1) {
            f.mods |= Diphthong;
        }
        return f;
    }
    if (all_in(consonants())) {
        f.c = consonants().at(base.front());
        if (base.size() > 1) {
            const Consonant last = consonants().at(base.back());
            if (f.c.manner == Stop && last.manner == Fricative) {
                f.c.manner = Affricate;
                f.c.place = last.place;
            } else if (base == U"sx") {
                f.c.manner = Fricative;
                f.c.place = Postalveolar;
            }
        }
        return f;
    }
    return std::nullopt;
}

int popcount(uint32_t x) {
    int n = 0;
    for (; x != 0; x &= x - 1) {
        ++n;
    }
    return n;
}

double distance(const Features & f, const Features & g) {
    if (f.vowel != g.vowel) {
        return 10.0;
    }
    const double d = 0.25 * popcount((f.mods ^ g.mods) & kDistanceMods);
    if (!f.vowel) {
        return d + 1.5 * std::abs(kManner[f.c.manner] - kManner[g.c.manner]) +
               0.6 * std::abs(kPlace[f.c.place] - kPlace[g.c.place]) + 0.5 * (f.c.voiced != g.c.voiced ? 1 : 0);
    }
    return d + std::abs(f.v.height - g.v.height) + 0.75 * std::abs(f.v.backness - g.v.backness) +
           0.75 * (f.v.rounded != g.v.rounded ? 1 : 0);
}

std::vector<std::string> segments(const std::string & token) {
    std::vector<CodePoints> out;
    for (const char32_t cp : expand_precomposed(token)) {
        if (modifiers().count(cp) != 0 && !out.empty()) {
            out.back().push_back(cp);
        } else if (vowels().count(cp) != 0 || consonants().count(cp) != 0) {
            out.emplace_back(1, cp);
        }
    }
    std::vector<std::string> result;
    for (const auto & s : out) {
        result.push_back(unicode::encode(s));
    }
    return result;
}

}  // namespace

std::vector<std::string> nearest_units(const std::string & token, const std::vector<std::string> & inventory) {
    std::vector<std::pair<std::string, Features>> feats;
    bool has_glottal = false;
    for (const auto & unit : inventory) {
        if (const auto f = features(unit)) {
            feats.emplace_back(unit, *f);
            has_glottal = has_glottal || (!f->vowel && f->c.place == Glottal);
        }
    }
    const auto find = [&](const std::string & unit) -> const Features * {
        for (const auto & [name, f] : feats) {
            if (name == unit) {
                return &f;
            }
        }
        return nullptr;
    };
    const auto one = [&](const Features & f) -> std::vector<std::string> {
        if (!f.vowel && f.c.place == Glottal && !has_glottal) {
            return {};
        }
        const bool same_class = !f.vowel && (f.c.manner == Rhotic || f.c.manner == Lateral);
        bool any_same = false;
        if (same_class) {
            for (const auto & [name, g] : feats) {
                any_same = any_same || (!g.vowel && g.c.manner == f.c.manner);
            }
        }
        const std::string * best = nullptr;
        double best_distance = 0.0;
        for (const auto & [name, g] : feats) {
            if (any_same && !(!g.vowel && g.c.manner == f.c.manner)) {
                continue;
            }
            const double d = distance(f, g);
            if (best == nullptr || d < best_distance || (d == best_distance && name < *best)) {
                best = &name;
                best_distance = d;
            }
        }
        if (best == nullptr) {
            return {};
        }
        return {*best};
    };

    if (find(token) != nullptr) {
        return {token};
    }
    const auto segs = segments(token);
    if (const auto f = features(token)) {
        auto best = one(*f);
        if (segs.size() <= 1 || best.empty() ||
            ((f->mods & Diphthong) == 0 && distance(*f, *find(best.front())) <= 1.0)) {
            return best;
        }
    }
    std::vector<std::string> out;
    for (const auto & s : segs) {
        if (find(s) != nullptr) {
            out.push_back(s);
            continue;
        }
        if (const auto f = features(s)) {
            const auto best = one(*f);
            out.insert(out.end(), best.begin(), best.end());
        }
    }
    return out;
}

}  // namespace engine::community_models::nyra_forced_aligner
