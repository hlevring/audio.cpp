#include "engine/community_models/nyra_forced_aligner/text.h"

#include "engine/community_models/nyra_forced_aligner/g2p.h"
#include "engine/community_models/nyra_forced_aligner/ipa.h"
#include "engine/framework/io/json.h"
#include "unicode.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace engine::community_models::nyra_forced_aligner {

namespace {

using unicode::CodePoints;
using unicode::decode;
using unicode::encode;
using unicode::is_word;
using unicode::lower;
using unicode::split;

bool is_ascii_alpha(char32_t cp) {
    return (cp >= U'A' && cp <= U'Z') || (cp >= U'a' && cp <= U'z');
}

// re.sub(r"^[^KEEP]+|[^KEEP]+$", "", s) for a keep predicate.
template <typename LeadKeep, typename TailKeep>
CodePoints strip_edges(const CodePoints & s, LeadKeep && lead_keep, TailKeep && tail_keep) {
    size_t begin = 0;
    while (begin < s.size() && !lead_keep(s[begin])) {
        ++begin;
    }
    size_t end = s.size();
    while (end > begin && !tail_keep(s[end - 1])) {
        --end;
    }
    return s.substr(begin, end - begin);
}

CodePoints strip_chars(const CodePoints & s, const CodePoints & chars) {
    const auto keep = [&](char32_t cp) { return chars.find(cp) == CodePoints::npos; };
    return strip_edges(s, keep, keep);
}

Pronunciation split_units_view(std::string_view value) {
    Pronunciation out;
    size_t i = 0;
    while (i < value.size()) {
        while (i < value.size() && value[i] == ' ') {
            ++i;
        }
        size_t j = i;
        while (j < value.size() && value[j] != ' ') {
            ++j;
        }
        if (j > i) {
            out.emplace_back(value.substr(i, j - i));
        }
        i = j;
    }
    return out;
}

bool all_known(const LanguageModel & model, const Pronunciation & pron) {
    return std::all_of(pron.begin(), pron.end(), [&](const std::string & p) { return model.has_phone(p); });
}

// ---- English path (aligner.Aligner.tokenize) -------------------------------

const std::map<std::string, Pronunciation> & consonant_phones() {
    static const std::map<std::string, Pronunciation> table = {
        {"b", {"B"}}, {"c", {"K"}}, {"d", {"D"}}, {"f", {"F"}}, {"g", {"G"}}, {"h", {"HH"}},
        {"j", {"JH"}}, {"k", {"K"}}, {"l", {"L"}}, {"m", {"M"}}, {"n", {"N"}}, {"p", {"P"}},
        {"q", {"K"}}, {"r", {"R"}}, {"s", {"S"}}, {"t", {"T"}}, {"v", {"V"}}, {"w", {"W"}},
        {"x", {"K", "S"}}, {"z", {"Z"}},
    };
    return table;
}

const std::map<std::string, Pronunciation> & digraph_phones() {
    static const std::map<std::string, Pronunciation> table = {
        {"th", {"TH"}}, {"ch", {"CH"}}, {"sh", {"SH"}}, {"wh", {"W"}}, {"ph", {"F"}},
    };
    return table;
}

// "th-" / "resched-," -> "th" / "resched"
std::optional<std::string> cutoff_stem(const CodePoints & raw) {
    if (raw.empty() || !is_ascii_alpha(raw[0])) {
        return std::nullopt;
    }
    size_t i = 1;
    while (i < raw.size() && (is_ascii_alpha(raw[i]) || raw[i] == U'\'')) {
        ++i;
    }
    const size_t stem_end = i;
    if (i >= raw.size() || raw[i] != U'-') {
        return std::nullopt;
    }
    while (i < raw.size() && raw[i] == U'-') {
        ++i;
    }
    static const CodePoints trailing = U".,!?;:\u2026";
    for (; i < raw.size(); ++i) {
        if (trailing.find(raw[i]) == CodePoints::npos) {
            return std::nullopt;
        }
    }
    return encode(lower(raw.substr(0, stem_end)));
}

std::optional<Pronunciation> consonant_fragment_pron(const std::string & stem) {
    if (stem.find_first_of("aeiouy") != std::string::npos) {
        return std::nullopt;
    }
    Pronunciation out;
    size_t i = 0;
    while (i < stem.size()) {
        if (i + 1 < stem.size()) {
            const auto digraph = digraph_phones().find(stem.substr(i, 2));
            if (digraph != digraph_phones().end()) {
                out.insert(out.end(), digraph->second.begin(), digraph->second.end());
                i += 2;
                continue;
            }
        }
        const auto single = consonant_phones().find(stem.substr(i, 1));
        if (single == consonant_phones().end()) {
            return std::nullopt;
        }
        out.insert(out.end(), single->second.begin(), single->second.end());
        ++i;
    }
    if (out.empty()) {
        return std::nullopt;
    }
    return out;
}

std::vector<std::string> word_candidates(const CodePoints & word) {
    std::vector<std::string> out;
    if (word.empty()) {
        return out;
    }
    const auto add = [&](const std::string & candidate) {
        if (!candidate.empty() && std::find(out.begin(), out.end(), candidate) == out.end()) {
            out.push_back(candidate);
        }
    };
    out.push_back(encode(word));
    static const CodePoints keep_chars = U"[]<>*=";
    const auto keep = [](char32_t cp) { return is_word(cp) || keep_chars.find(cp) != CodePoints::npos; };
    const CodePoints stripped = strip_edges(word, keep, keep);
    add(encode(stripped));
    const CodePoints low = lower(stripped.empty() ? word : stripped);
    add(encode(low));
    if (!low.empty() && low.back() == U'*' && low.size() > 1) {
        add(encode(low.substr(0, low.size() - 1)));
    }
    static const CodePoints ext_prefix = U"<ext-";
    if (low.size() > ext_prefix.size() && low.compare(0, ext_prefix.size(), ext_prefix) == 0 && low.back() == U'>') {
        add(encode(low.substr(ext_prefix.size(), low.size() - ext_prefix.size() - 1)));
    }
    return out;
}

std::optional<std::string> preferred_oov_form(const std::vector<std::string> & candidates) {
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
        if (!it->empty() && !(it->front() == '[' && it->back() == ']')) {
            return *it;
        }
    }
    return std::nullopt;
}

Tokenization tokenize_english(
    const LanguageModel & model,
    const std::string & text,
    const PronunciationOverrides & overrides,
    UnknownWords unknown_words) {
    Tokenization out;
    std::unordered_map<std::string, PronunciationList> added;
    const auto lookup = [&](const std::string & form) -> const PronunciationList * {
        if (const auto it = overrides.find(form); it != overrides.end()) {
            return &it->second;
        }
        if (const auto it = added.find(form); it != added.end()) {
            return &it->second;
        }
        if (const auto it = model.lexicon.find(form); it != model.lexicon.end()) {
            return &it->second;
        }
        return nullptr;
    };
    const auto pronounce = [&](const std::string & form) -> std::optional<Pronunciation> {
        if (const auto it = model.manual_pronunciations.find(form); it != model.manual_pronunciations.end()) {
            return it->second;
        }
        return std::nullopt;
    };
    std::unordered_map<std::string, std::string> tag_canon;
    for (const auto & [tag, unit] : model.sound_tags) {
        if (model.lexicon.count(tag) != 0) {
            tag_canon.emplace(lower(tag), tag);
        }
    }
    const auto push = [&](const std::string & form, const CodePoints & raw, const PronunciationList & prons) {
        out.tokens.push_back(Token{form, encode(raw), prons, static_cast<int32_t>(out.tokens.size())});
    };
    const auto unknown = [&](const std::string & form, const CodePoints & raw) {
        if (unknown_words == UnknownWords::Estimate) {
            out.tokens.push_back(Token{form, encode(raw), {}, static_cast<int32_t>(out.tokens.size()), true});
        } else {
            out.skipped.push_back(encode(raw));
        }
    };
    static const CodePoints core_strip = U".,!?;:\u2026\"'()";
    for (const auto & raw : split(decode(text))) {
        const std::string core = encode(lower(strip_chars(raw, core_strip)));
        if (const auto tag = tag_canon.find(core); tag != tag_canon.end()) {
            push(tag->second, raw, *lookup(tag->second));
            continue;
        }
        if (const auto stem = cutoff_stem(raw)) {
            const std::string form = *stem + "*";
            if (overrides.count(form) == 0) {
                const auto fragment = consonant_fragment_pron(*stem);
                if (fragment.has_value() && all_known(model, *fragment)) {
                    added[form] = {*fragment};
                } else if (lookup(form) == nullptr) {
                    const auto pron = pronounce(form);
                    if (pron.has_value() && all_known(model, *pron)) {
                        added[form] = {*pron};
                    }
                }
            }
            if (const auto * prons = lookup(form)) {
                push(form, raw, *prons);
            } else {
                unknown(form, raw);
            }
            continue;
        }
        const auto candidates = word_candidates(raw);
        if (candidates.empty()) {
            continue;
        }
        std::optional<std::string> form;
        for (const auto & candidate : candidates) {
            if (overrides.count(candidate) != 0) {
                form = candidate;
                break;
            }
        }
        if (!form.has_value()) {
            for (const auto & candidate : candidates) {
                if (lookup(candidate) != nullptr) {
                    form = candidate;
                    break;
                }
            }
        }
        if (!form.has_value()) {
            const auto oov = preferred_oov_form(candidates);
            const auto pron = oov.has_value() ? pronounce(*oov) : std::nullopt;
            if (pron.has_value() && all_known(model, *pron)) {
                added[*oov] = {*pron};
                form = oov;
            } else {
                unknown(oov.value_or(candidates.front()), raw);
                continue;
            }
        }
        push(*form, raw, *lookup(*form));
    }
    return out;
}

// ---- Pronouncer path (lang/__init__.py, lang/units.py) ---------------------

const std::map<std::string, std::string> & sound_units() {
    static const std::map<std::string, std::string> table = {
        {"uh", "FUH"}, {"um", "FUM"}, {"laughter", "LAU"}, {"breath", "BRE"}, {"sigh", "SGH"},
        {"cough", "COF"}, {"throatclearing", "TCL"}, {"sniff", "SNF"}, {"lipsmack", "LPS"},
        {"yawn", "YWN"}, {"noise", "NSN"}, {"crying", "CRY"}, {"scream", "SCR"}, {"sneeze", "SNZ"},
    };
    return table;
}

// lang/__init__.py STRIP_STRESS: stress accents written in the text are not part of the word.
bool strips_stress(const std::string & language) {
    return language == "ru" || language == "uk";
}

// "[Name]" with ASCII letters only -> lower-case name.
std::optional<CodePoints> tag_name(const CodePoints & w) {
    if (w.size() < 3 || w.front() != U'[' || w.back() != U']') {
        return std::nullopt;
    }
    for (size_t i = 1; i + 1 < w.size(); ++i) {
        if (!is_ascii_alpha(w[i])) {
            return std::nullopt;
        }
    }
    return lower(w.substr(1, w.size() - 2));
}

// units.normalise()
CodePoints normalize_code_points(const CodePoints & text, bool strip_stress) {
    CodePoints mapped;
    mapped.reserve(text.size());
    for (const char32_t cp : text) {
        switch (cp) {
            case 0x00AD: case 0x200B: case 0x200C: case 0x200D: case 0x2060: case 0xFEFF:
                break;
            case 0x02BC: case 0x2019: case 0x02B9: case 0x2032: case 0x0060: case 0x00B4:
                mapped.push_back(U'\'');
                break;
            default:
                mapped.push_back(cp);
        }
    }
    CodePoints joined;
    for (const auto & word : split(unicode::nfc(mapped))) {
        if (!joined.empty()) {
            joined.push_back(U' ');
        }
        joined += unicode::fix_mojibake(word);
    }
    if (!strip_stress) {
        return joined;
    }
    CodePoints unstressed;
    for (const char32_t cp : unicode::nfd(joined)) {
        if (cp != 0x0301 && cp != 0x0300) {
            unstressed.push_back(cp);
        }
    }
    return unicode::nfc(unstressed);
}

// units.tokens() for one whitespace-free token.
std::optional<std::string> unit_token(const CodePoints & raw_token, bool strip_stress) {
    const CodePoints text = normalize_code_points(raw_token, strip_stress);
    if (text.find(char32_t{0xFFFD}) != CodePoints::npos) {
        return std::nullopt;
    }
    const auto parts = split(text);
    if (parts.empty()) {
        return std::nullopt;
    }
    const CodePoints & raw = parts.front();
    const CodePoints w = strip_edges(
        raw,
        [](char32_t cp) { return is_word(cp) || cp == U'['; },
        [](char32_t cp) { return is_word(cp) || cp == U']' || cp == U'*'; });
    if (const auto tag = tag_name(w)) {
        return encode(U"[" + *tag + U"]");
    }
    const CodePoints low = lower(w);
    static const CodePoints separators = U".@/_:+";
    CodePoints joined;
    for (size_t i = 0; i < low.size(); ++i) {
        const bool separator = separators.find(low[i]) != CodePoints::npos && i > 0 && i + 1 < low.size() &&
                               is_word(low[i - 1]) && is_word(low[i + 1]);
        joined.push_back(separator ? U'-' : low[i]);
    }
    CodePoints kept;
    for (const char32_t cp : joined) {
        if (is_word(cp) || cp == U'\'' || cp == U'-' || cp == U'*' || cp == U'[' || cp == U']') {
            kept.push_back(cp);
        }
    }
    const CodePoints trimmed = strip_chars(kept, U"'-");
    if (strip_chars(trimmed, U"*").empty()) {
        return std::nullopt;
    }
    return encode(trimmed);
}

std::optional<std::string> pronouncer_key(const CodePoints & raw, bool strip_stress) {
    if (!raw.empty() && raw.front() == U'[') {
        return unit_token(raw, strip_stress);
    }
    // r"^(.*\w)-+([^\w\[\]*]*)$": a cut-off ends in hyphens after its last word character.
    size_t last_word = CodePoints::npos;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (is_word(raw[i])) {
            last_word = i;
        }
    }
    bool cutoff = last_word != CodePoints::npos && last_word + 1 < raw.size() && raw[last_word + 1] == U'-';
    if (cutoff) {
        for (size_t i = last_word + 2; i < raw.size(); ++i) {
            if (raw[i] == U'[' || raw[i] == U']' || raw[i] == U'*') {
                cutoff = false;
                break;
            }
        }
    }
    return unit_token(cutoff ? raw.substr(0, last_word + 1) + U"*" : raw, strip_stress);
}

std::optional<Pronunciation> nst_compound(const LanguageModel & model, const CodePoints & word, int depth) {
    const auto lookup = [&](const CodePoints & w) -> std::optional<Pronunciation> {
        const auto value = model.nst_lexicon.find(encode(w));
        if (!value.has_value()) {
            return std::nullopt;
        }
        return split_units_view(*value);
    };
    if (auto direct = lookup(word)) {
        return direct;
    }
    if (depth > 3 || word.size() < 6) {
        return std::nullopt;
    }
    static const std::vector<CodePoints> danish_links = {U"s", U"e"};
    static const std::vector<CodePoints> swedish_links = {U"s", U"e", U"a", U"u", U"o"};
    const auto & links = model.language == "sv" ? swedish_links : danish_links;
    for (size_t k = word.size() - 3; k > 2; --k) {
        const auto head = lookup(word.substr(0, k));
        if (!head.has_value()) {
            continue;
        }
        const CodePoints tail = word.substr(k);
        if (auto rest = nst_compound(model, tail, depth + 1)) {
            Pronunciation out = *head;
            out.insert(out.end(), rest->begin(), rest->end());
            return out;
        }
        for (const auto & link : links) {
            if (tail.size() > link.size() + 2 && tail.compare(0, link.size(), link) == 0) {
                if (auto rest = nst_compound(model, tail.substr(link.size()), depth + 1)) {
                    // The reference reads a link missing from the lexicon with eSpeak NG; without it the link is silent.
                    const Pronunciation link_pron = lookup(link).value_or(Pronunciation{});
                    Pronunciation out = *head;
                    out.insert(out.end(), link_pron.begin(), link_pron.end());
                    out.insert(out.end(), rest->begin(), rest->end());
                    return out;
                }
            }
        }
    }
    return std::nullopt;
}

// The language's G2P for one word key, before fitting onto the model's phones.
std::optional<Units> g2p_units(const LanguageModel & model, const std::string & key) {
    if (model.g2p_kind == "nordic") {
        return nst_pronunciation(model, key);
    }
    if (model.g2p_kind == "german") {
        return german_units(model.german, key);
    }
    if (model.g2p_kind == "korean") {
        return korean_units(encode(unicode::remove_all(unicode::remove_all(decode(key), U'*'), U'-')));
    }
    if (model.g2p_kind == "ukrainian") {
        return ukrainian_units(encode(unicode::remove_all(decode(key), U'*')));
    }
    return std::nullopt;
}

// Pronouncer._fit: units the model does not have (or vocal-sound units) -> the nearest speech units it has.
class UnitFitter {
public:
    explicit UnitFitter(const LanguageModel & model) : model_(model) {
        for (const auto & [tag, unit] : model.sound_tags) {
            sounds_.insert(unit);
        }
        for (const auto & phone : model.id_to_phone) {
            if (!phone.empty() && phone != "SIL" && phone != "<eps>" && sounds_.count(phone) == 0) {
                speech_.push_back(phone);
            }
        }
        std::sort(speech_.begin(), speech_.end());
    }

    std::optional<Pronunciation> operator()(const std::optional<Units> & units) {
        if (!units.has_value() || units->empty()) {
            return std::nullopt;
        }
        Pronunciation out;
        for (const auto & u : *units) {
            if (!model_.has_phone(u) || sounds_.count(u) != 0) {
                auto it = near_.find(u);
                if (it == near_.end()) {
                    it = near_.emplace(u, nearest_units(u, speech_)).first;
                }
                out.insert(out.end(), it->second.begin(), it->second.end());
            } else {
                out.push_back(u);
            }
        }
        if (out.empty()) {
            return std::nullopt;
        }
        return out;
    }

private:
    const LanguageModel & model_;
    std::set<std::string> sounds_;
    std::vector<std::string> speech_;
    std::map<std::string, std::vector<std::string>> near_;
};

// Pronouncer.__call__
Tokenization tokenize_pronouncer(
    const LanguageModel & model,
    const std::string & text,
    const PronunciationOverrides & overrides,
    UnknownWords unknown_words) {
    const bool strip = strips_stress(model.language);
    std::vector<std::pair<std::string, std::string>> pairs;  // (original token, key)
    for (const auto & raw : split(normalize_code_points(decode(text), strip))) {
        if (auto key = pronouncer_key(raw, strip)) {
            pairs.emplace_back(encode(raw), std::move(*key));
        }
    }
    std::vector<std::pair<std::string, std::string>> words;  // (key, original)
    std::map<std::string, std::optional<Units>> fresh;
    if (model.g2p_kind == "japanese") {
        if (!model.mecab) {
            throw std::runtime_error("nyra forced aligner Japanese has no MeCab dictionary");
        }
        std::vector<std::string> chunks;
        for (const auto & [raw, key] : pairs) {
            if (key.front() != '[') {
                chunks.push_back(key);
            }
        }
        size_t j = 0;
        for (const auto & [raw, key] : pairs) {
            if (key.front() == '[') {
                words.emplace_back(key, raw);
                continue;
            }
            const std::vector<std::string> following(chunks.begin() + static_cast<std::ptrdiff_t>(j + 1), chunks.end());
            for (auto & [word, units] : japanese_chunk(*model.mecab, key, following)) {
                const bool fragment = !word.empty() && word.back() == '*';
                std::string original = word.substr(0, word.find_last_not_of('*') + 1);
                if (const size_t underscore = original.rfind('_'); underscore != std::string::npos) {
                    original.resize(underscore);
                }
                words.emplace_back(word, original + (fragment ? "*" : ""));
                if (model.lexicon.count(word) == 0 && overrides.count(word) == 0) {
                    fresh[word] = std::move(units);
                }
            }
            ++j;
        }
    } else {
        for (const auto & [raw, key] : pairs) {
            words.emplace_back(key, raw);
            if (key.front() != '[' && model.lexicon.count(key) == 0 && overrides.count(key) == 0 &&
                fresh.count(key) == 0) {
                fresh.emplace(key, g2p_units(model, key));
            }
        }
    }
    std::unordered_map<std::string, PronunciationList> added;
    UnitFitter fit(model);
    for (const auto & [key, units] : fresh) {
        if (auto fitted = fit(units)) {
            added.emplace(key, PronunciationList{std::move(*fitted)});
        }
    }
    Tokenization out;
    for (const auto & [key, raw] : words) {
        const PronunciationList * prons = nullptr;
        PronunciationList tag_prons;
        if (key.front() == '[') {
            const auto name = tag_name(decode(key));
            const auto unit = name.has_value() ? sound_units().find(encode(*name)) : sound_units().end();
            if (unit != sound_units().end() && model.has_phone(unit->second)) {
                tag_prons = {{unit->second}};
                prons = &tag_prons;
            }
        } else if (const auto it = overrides.find(key); it != overrides.end()) {
            prons = &it->second;
        } else if (const auto lex = model.lexicon.find(key); lex != model.lexicon.end()) {
            prons = &lex->second;
        } else if (const auto add = added.find(key); add != added.end()) {
            prons = &add->second;
        }
        if (prons == nullptr) {
            if (unknown_words == UnknownWords::Estimate && key.front() != '[') {
                out.tokens.push_back(Token{key, raw, {}, static_cast<int32_t>(out.tokens.size()), true});
            } else {
                out.skipped.push_back(raw);
            }
            continue;
        }
        out.tokens.push_back(Token{key, raw, *prons, static_cast<int32_t>(out.tokens.size())});
    }
    return out;
}

}  // namespace

std::string normalize_transcript(const std::string & text, bool strip_stress) {
    return encode(normalize_code_points(decode(text), strip_stress));
}

std::optional<std::string> word_key(const std::string & raw_utf8, bool strip_stress) {
    return pronouncer_key(decode(raw_utf8), strip_stress);
}

std::optional<Pronunciation> nst_pronunciation(const LanguageModel & model, const std::string & word) {
    const CodePoints s = unicode::remove_all(decode(word), U'*');
    if (const auto value = model.nst_lexicon.find(encode(s))) {
        return split_units_view(*value);
    }
    std::vector<CodePoints> parts;
    size_t start = 0;
    while (start <= s.size()) {
        size_t dash = s.find(U'-', start);
        if (dash == CodePoints::npos) {
            dash = s.size();
        }
        if (dash > start) {
            parts.push_back(s.substr(start, dash - start));
        }
        start = dash + 1;
    }
    if (parts.empty()) {
        return std::nullopt;
    }
    Pronunciation out;
    for (const auto & part : parts) {
        const auto pron = nst_compound(model, part, 0);
        if (!pron.has_value()) {
            return std::nullopt;
        }
        out.insert(out.end(), pron->begin(), pron->end());
    }
    return out;
}

PronunciationOverrides parse_pronunciation_overrides(const std::string & json, const LanguageModel & model) {
    PronunciationOverrides out;
    if (json.empty()) {
        return out;
    }
    const auto root = io::json::parse(json);
    if (!root.is_object()) {
        throw std::runtime_error("nyra forced aligner pronunciations must be a JSON object");
    }
    const auto parse_one = [&](const std::string & word, const std::string & value) {
        Pronunciation pron;
        for (const auto & phone : split(decode(value))) {
            pron.push_back(encode(phone));
        }
        if (pron.empty()) {
            throw std::runtime_error("nyra forced aligner pronunciation for '" + word + "' is empty");
        }
        for (const auto & phone : pron) {
            if (!model.has_phone(phone)) {
                throw std::runtime_error("nyra forced aligner pronunciation for '" + word + "' uses unknown phone '" +
                                         phone + "'");
            }
        }
        return pron;
    };
    for (const auto & [word, value] : root.as_object()) {
        const std::string key = lower(word);
        PronunciationList prons;
        if (value.is_string()) {
            prons.push_back(parse_one(word, value.as_string()));
        } else if (value.is_array()) {
            for (const auto & alternative : value.as_array()) {
                prons.push_back(parse_one(word, alternative.as_string()));
            }
        } else {
            throw std::runtime_error("nyra forced aligner pronunciation for '" + word + "' must be a string or array");
        }
        if (prons.empty()) {
            throw std::runtime_error("nyra forced aligner pronunciation for '" + word + "' has no alternatives");
        }
        out[key] = std::move(prons);
    }
    return out;
}

Tokenization tokenize_transcript(
    const LanguageModel & model,
    const std::string & text,
    const PronunciationOverrides & overrides,
    UnknownWords unknown_words) {
    if (model.g2p_kind.empty()) {
        return tokenize_english(model, text, overrides, unknown_words);
    }
    return tokenize_pronouncer(model, text, overrides, unknown_words);
}

}  // namespace engine::community_models::nyra_forced_aligner
