#include "engine/community_models/nyra_forced_aligner/g2p.h"

#include "unicode.h"

#include <algorithm>
#include <map>

namespace engine::community_models::nyra_forced_aligner {

namespace {

using unicode::CodePoints;
using unicode::decode;
using unicode::encode;

Units split_units(std::string_view value) {
    Units out;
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

std::vector<CodePoints> split_on(const CodePoints & s, char32_t separator) {
    std::vector<CodePoints> parts;
    size_t start = 0;
    while (start <= s.size()) {
        size_t end = s.find(separator, start);
        if (end == CodePoints::npos) {
            end = s.size();
        }
        if (end > start) {
            parts.push_back(s.substr(start, end - start));
        }
        start = end + 1;
    }
    return parts;
}

// ---- German (german.py, german_phonemizer.py) ------------------------------

const std::map<std::string, std::string> & sound_unit_names() {
    static const std::map<std::string, std::string> table = {
        {"uh", "FUH"}, {"um", "FUM"}, {"laughter", "LAU"}, {"breath", "BRE"}, {"sigh", "SGH"},
        {"cough", "COF"}, {"throatclearing", "TCL"}, {"sniff", "SNF"}, {"lipsmack", "LPS"},
        {"yawn", "YWN"}, {"noise", "NSN"}, {"crying", "CRY"}, {"scream", "SCR"}, {"sneeze", "SNZ"},
    };
    return table;
}

// unit_name(): <uh> -> FUH, a: -> aː
std::string german_unit_name(const std::string & phoneme) {
    if (!phoneme.empty() && phoneme.front() == '<') {
        const size_t first = phoneme.find_first_not_of("<>");
        const size_t last = phoneme.find_last_not_of("<>");
        const std::string name = first == std::string::npos ? "" : phoneme.substr(first, last - first + 1);
        const auto it = sound_unit_names().find(name);
        return it != sound_unit_names().end() ? it->second : phoneme;
    }
    std::string out;
    for (const char c : phoneme) {
        if (c == ':') {
            out += "\u02D0";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// ---- Korean (korean.py) ----------------------------------------------------

constexpr char32_t kOnsets[] = U"ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ";
constexpr char32_t kVowels[] = U"ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ";
constexpr char32_t kCodas[] = U"\0ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ";

const std::map<char32_t, Units> & korean_vowels() {
    static const std::map<char32_t, Units> table = {
        {U'ㅏ', {"a"}}, {U'ㅐ', {"e"}}, {U'ㅑ', {"j", "a"}}, {U'ㅒ', {"j", "e"}}, {U'ㅓ', {"ʌ"}},
        {U'ㅔ', {"e"}}, {U'ㅕ', {"j", "ʌ"}}, {U'ㅖ', {"j", "e"}}, {U'ㅗ', {"o"}}, {U'ㅘ', {"w", "a"}},
        {U'ㅙ', {"w", "e"}}, {U'ㅚ', {"w", "e"}}, {U'ㅛ', {"j", "o"}}, {U'ㅜ', {"u"}}, {U'ㅝ', {"w", "ʌ"}},
        {U'ㅞ', {"w", "e"}}, {U'ㅟ', {"w", "i"}}, {U'ㅠ', {"j", "u"}}, {U'ㅡ', {"ɯ"}}, {U'ㅢ', {"ɰ", "i"}},
        {U'ㅣ', {"i"}},
    };
    return table;
}

const std::map<char32_t, std::string> & korean_onset_units() {
    static const std::map<char32_t, std::string> table = {
        {U'ㄱ', "k"}, {U'ㄲ', "k͈"}, {U'ㄴ', "n"}, {U'ㄷ', "t"}, {U'ㄸ', "t͈"}, {U'ㄹ', "ɾ"}, {U'ㅁ', "m"},
        {U'ㅂ', "p"}, {U'ㅃ', "p͈"}, {U'ㅅ', "s"}, {U'ㅆ', "s͈"}, {U'ㅇ', ""}, {U'ㅈ', "tɕ"}, {U'ㅉ', "tɕ͈"},
        {U'ㅊ', "tɕʰ"}, {U'ㅋ', "kʰ"}, {U'ㅌ', "tʰ"}, {U'ㅍ', "pʰ"}, {U'ㅎ', "h"},
    };
    return table;
}

const std::map<char32_t, char32_t> & korean_tense() {
    static const std::map<char32_t, char32_t> table = {
        {U'ㄱ', U'ㄲ'}, {U'ㄷ', U'ㄸ'}, {U'ㅂ', U'ㅃ'}, {U'ㅅ', U'ㅆ'}, {U'ㅈ', U'ㅉ'},
    };
    return table;
}

const std::map<char32_t, char32_t> & korean_aspirate() {
    static const std::map<char32_t, char32_t> table = {
        {U'ㄱ', U'ㅋ'}, {U'ㄷ', U'ㅌ'}, {U'ㅂ', U'ㅍ'}, {U'ㅈ', U'ㅊ'},
    };
    return table;
}

std::pair<char32_t, char32_t> korean_split(char32_t coda) {
    static const std::map<char32_t, std::pair<char32_t, char32_t>> table = {
        {U'ㄳ', {U'ㄱ', U'ㅅ'}}, {U'ㄵ', {U'ㄴ', U'ㅈ'}}, {U'ㄶ', {U'ㄴ', U'ㅎ'}}, {U'ㄺ', {U'ㄹ', U'ㄱ'}},
        {U'ㄻ', {U'ㄹ', U'ㅁ'}}, {U'ㄼ', {U'ㄹ', U'ㅂ'}}, {U'ㄽ', {U'ㄹ', U'ㅅ'}}, {U'ㄾ', {U'ㄹ', U'ㅌ'}},
        {U'ㄿ', {U'ㄹ', U'ㅍ'}}, {U'ㅀ', {U'ㄹ', U'ㅎ'}}, {U'ㅄ', {U'ㅂ', U'ㅅ'}}, {U'ㄲ', {0, U'ㄲ'}},
        {U'ㅆ', {0, U'ㅆ'}},
    };
    const auto it = table.find(coda);
    return it != table.end() ? it->second : std::pair<char32_t, char32_t>{0, coda};
}

std::string korean_neutral(char32_t coda) {
    static const std::map<char32_t, std::string> table = {
        {U'ㄱ', "k"}, {U'ㄲ', "k"}, {U'ㅋ', "k"}, {U'ㄳ', "k"}, {U'ㄺ', "k"}, {U'ㄴ', "n"}, {U'ㄵ', "n"},
        {U'ㄶ', "n"}, {U'ㄷ', "t"}, {U'ㅅ', "t"}, {U'ㅆ', "t"}, {U'ㅈ', "t"}, {U'ㅊ', "t"}, {U'ㅌ', "t"},
        {U'ㅎ', "t"}, {U'ㄹ', "l"}, {U'ㄼ', "l"}, {U'ㄽ', "l"}, {U'ㄾ', "l"}, {U'ㅀ', "l"}, {U'ㅁ', "m"},
        {U'ㄻ', "m"}, {U'ㅂ', "p"}, {U'ㅍ', "p"}, {U'ㅄ', "p"}, {U'ㄿ', "p"}, {U'ㅇ', "ŋ"},
    };
    const auto it = table.find(coda);
    return it != table.end() ? it->second : "";
}

struct Syllable {
    char32_t onset;
    char32_t vowel;
    char32_t coda;  // 0: none
};

bool in(char32_t c, std::u32string_view set) {
    return c != 0 && set.find(c) != std::u32string_view::npos;
}

// ---- Japanese (japanese.py) ------------------------------------------------

struct Mora {
    enum Kind { Cv, Nasal, Sokuon, Long } kind = Cv;
    std::string c;
    std::string v;
};

const std::map<char32_t, std::pair<std::string, std::string>> & kana_table() {
    static const std::map<char32_t, std::pair<std::string, std::string>> table = [] {
        std::map<char32_t, std::pair<std::string, std::string>> t;
        const std::vector<std::pair<std::string, std::u32string>> rows = {
            {"", U"アイウエオ"}, {"k", U"カキクケコ"}, {"ɡ", U"ガギグゲゴ"}, {"s", U"サシスセソ"},
            {"z", U"ザジズゼゾ"}, {"t", U"タチツテト"}, {"d", U"ダヂヅデド"}, {"n", U"ナニヌネノ"},
            {"h", U"ハヒフヘホ"}, {"b", U"バビブベボ"}, {"p", U"パピプペポ"}, {"m", U"マミムメモ"},
            {"ɾ", U"ラリルレロ"},
        };
        const char * vowels[] = {"a", "i", "ɯ", "e", "o"};
        for (const auto & [c, row] : rows) {
            for (size_t i = 0; i < 5; ++i) {
                t[row[i]] = {c, vowels[i]};
            }
        }
        const std::vector<std::pair<char32_t, std::pair<std::string, std::string>>> updates = {
            {U'シ', {"ɕ", "i"}}, {U'ジ', {"dʑ", "i"}}, {U'チ', {"tɕ", "i"}}, {U'ヂ', {"dʑ", "i"}},
            {U'ツ', {"ts", "ɯ"}}, {U'ヅ', {"z", "ɯ"}}, {U'ヒ', {"ç", "i"}}, {U'フ', {"ɸ", "ɯ"}},
            {U'ヤ', {"j", "a"}}, {U'ユ', {"j", "ɯ"}}, {U'ヨ', {"j", "o"}}, {U'ワ', {"w", "a"}},
            {U'ヰ', {"", "i"}}, {U'ヱ', {"", "e"}}, {U'ヲ', {"", "o"}}, {U'ヴ', {"b", "ɯ"}},
            {U'ヮ', {"w", "a"}},
        };
        for (const auto & [k, cv] : updates) {
            t[k] = cv;
        }
        return t;
    }();
    return table;
}

const std::map<std::string, std::string> & palatal() {
    static const std::map<std::string, std::string> table = {
        {"k", "kʲ"}, {"ɡ", "ɡʲ"}, {"n", "ɲ"}, {"h", "ç"}, {"b", "bʲ"}, {"p", "pʲ"}, {"m", "mʲ"},
        {"ɾ", "ɾʲ"}, {"ɕ", "ɕ"}, {"dʑ", "dʑ"}, {"tɕ", "tɕ"}, {"ç", "ç"}, {"z", "dʑ"}, {"s", "ɕ"},
        {"t", "tɕ"}, {"d", "dʑ"}, {"ɸ", "ɸ"},
    };
    return table;
}

bool is_plain_vowel(const std::string & u) {
    return u == "a" || u == "i" || u == "ɯ" || u == "e" || u == "o";
}

CodePoints hira2kata(const CodePoints & s) {
    CodePoints out(s);
    for (auto & c : out) {
        if (c >= 0x3041 && c <= 0x3096) {
            c += 0x60;
        }
    }
    return out;
}

bool is_kana(const CodePoints & s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char32_t c) {
        return (c >= 0x30A1 && c <= 0x30FA) || (c >= 0x3041 && c <= 0x3096) || c == 0x30FC;
    });
}

std::optional<Units> kana_units_cp(const CodePoints & kana) {
    static const std::map<char32_t, std::string> small_y = {{U'ャ', "a"}, {U'ュ', "ɯ"}, {U'ョ', "o"}};
    static const std::map<char32_t, std::string> small_v = {
        {U'ァ', "a"}, {U'ィ', "i"}, {U'ゥ', "ɯ"}, {U'ェ', "e"}, {U'ォ', "o"}};
    std::vector<Mora> moras;
    for (const char32_t ch : hira2kata(kana)) {
        const bool after_cv = !moras.empty() && moras.back().kind == Mora::Cv;
        if (const auto it = kana_table().find(ch); it != kana_table().end()) {
            moras.push_back(Mora{Mora::Cv, it->second.first, it->second.second});
        } else if (const auto y = small_y.find(ch); y != small_y.end() && after_cv) {
            const std::string c = moras.back().c;
            const auto p = palatal().find(c);
            moras.back() = Mora{Mora::Cv, c.empty() ? "j" : (p != palatal().end() ? p->second : c), y->second};
        } else if (const auto sv = small_v.find(ch); sv != small_v.end() && after_cv) {
            std::string c = moras.back().c;
            const std::string v = moras.back().v;
            if (c.empty() && v == "ɯ") {
                c = "w";
            } else if (c.empty() && v == "i") {
                c = "j";
            }
            moras.back() = Mora{Mora::Cv, c, sv->second};
        } else if (ch == U'ン') {
            moras.push_back(Mora{Mora::Nasal, "", ""});
        } else if (ch == U'ッ') {
            moras.push_back(Mora{Mora::Sokuon, "", ""});
        } else if (ch == U'ー') {
            moras.push_back(Mora{Mora::Long, "", ""});
        } else {
            return std::nullopt;
        }
    }
    Units out;
    for (size_t i = 0; i < moras.size(); ++i) {
        const Mora & m = moras[i];
        switch (m.kind) {
            case Mora::Nasal:
                out.push_back("ɴ");
                break;
            case Mora::Sokuon: {
                const Mora * next = i + 1 < moras.size() ? &moras[i + 1] : nullptr;
                if (next != nullptr && next->kind == Mora::Cv && !next->c.empty()) {
                    const std::string & c = next->c;
                    out.push_back(c == "tɕ" || c == "ts" ? "t" : c == "dʑ" ? "d" : c);
                } else {
                    out.push_back("ʔ");
                }
                break;
            }
            case Mora::Long:
                if (!out.empty() && is_plain_vowel(out.back())) {
                    out.back() += "ː";
                }
                break;
            case Mora::Cv:
                if (!m.c.empty()) {
                    out.push_back(m.c);
                }
                if (m.c.empty() && !out.empty() && out.back() == m.v) {
                    out.back() = m.v + "ː";
                } else {
                    out.push_back(m.v);
                }
                break;
        }
    }
    if (out.empty()) {
        return std::nullopt;
    }
    return out;
}

const std::map<std::string, std::string> & romaji_table() {
    static const std::map<std::string, std::string> table = [] {
        std::map<std::string, std::string> t = {
            {"a", "ア"}, {"i", "イ"}, {"u", "ウ"}, {"e", "エ"}, {"o", "オ"}, {"shi", "シ"}, {"chi", "チ"},
            {"tsu", "ツ"}, {"fu", "フ"}, {"ji", "ジ"}, {"n'", "ン"},
        };
        const std::vector<std::pair<std::string, std::u32string>> rows = {
            {"k", U"カキクケコ"}, {"s", U"サシスセソ"}, {"t", U"タチツテト"}, {"n", U"ナニヌネノ"},
            {"h", U"ハヒフヘホ"}, {"m", U"マミムメモ"}, {"r", U"ラリルレロ"}, {"g", U"ガギグゲゴ"},
            {"z", U"ザジズゼゾ"}, {"d", U"ダヂヅデド"}, {"b", U"バビブベボ"}, {"p", U"パピプペポ"},
        };
        const char * vowels = "aiueo";
        for (const auto & [c, row] : rows) {
            for (size_t i = 0; i < 5; ++i) {
                t.emplace(c + vowels[i], encode(row[i]));
            }
        }
        t["ya"] = "ヤ";
        t["yu"] = "ユ";
        t["yo"] = "ヨ";
        t["wa"] = "ワ";
        t["wo"] = "ヲ";
        const std::vector<std::pair<std::string, std::string>> palatals = {
            {"k", "キ"}, {"g", "ギ"}, {"n", "ニ"}, {"h", "ヒ"}, {"b", "ビ"}, {"p", "ピ"}, {"m", "ミ"}, {"r", "リ"},
            {"sh", "シ"}, {"ch", "チ"}, {"j", "ジ"},
        };
        const char * small[] = {"ャ", "ュ", "ョ"};
        const char * vs = "auo";
        for (const auto & [c, k] : palatals) {
            for (size_t i = 0; i < 3; ++i) {
                const bool plain = c == "sh" || c == "ch" || c == "j";
                t[plain ? c + vs[i] : c + "y" + vs[i]] = k + small[i];
            }
        }
        return t;
    }();
    return table;
}

const std::map<std::string, std::string> & loans() {
    static const std::map<std::string, std::string> table = {
        {"gmail", "ジーメール"}, {"yahoo", "ヤフー"}, {"icloud", "アイクラウド"}, {"docomo", "ドコモ"},
        {"com", "コム"}, {"co", "コ"}, {"ne", "ネ"}, {"net", "ネット"}, {"org", "オルグ"},
        {"outlook", "アウトルック"}, {"hotmail", "ホットメール"}, {"info", "インフォ"}, {"mail", "メール"},
        {"line", "ライン"}, {"softbank", "ソフトバンク"}, {"au", "エーユー"}, {"ezweb", "イージーウェブ"},
        {"biglobe", "ビッグローブ"}, {"nifty", "ニフティ"}, {"ocn", "オーシーエヌ"},
    };
    return table;
}

const char * letter_name(char32_t c) {
    static const char * names[] = {
        "エー", "ビー", "シー", "ディー", "イー", "エフ", "ジー", "エイチ", "アイ", "ジェー", "ケー", "エル", "エム",
        "エヌ", "オー", "ピー", "キュー", "アール", "エス", "ティー", "ユー", "ブイ", "ダブリュー", "エックス", "ワイ",
        "ゼット",
    };
    return c >= U'a' && c <= U'z' ? names[c - U'a'] : nullptr;
}

std::optional<CodePoints> romaji_kana_cp(const CodePoints & word) {
    std::string out;
    size_t i = 0;
    static const CodePoints no_sokuon = U"aiueon";
    while (i < word.size()) {
        if (i + 1 < word.size() && word[i] == word[i + 1] && no_sokuon.find(word[i]) == CodePoints::npos) {
            out += "ッ";
            ++i;
            continue;
        }
        bool matched = false;
        for (size_t n = 3; n >= 1; --n) {
            const auto it = romaji_table().find(encode(word.substr(i, n)));
            if (it != romaji_table().end()) {
                out += it->second;
                i += n;
                matched = true;
                break;
            }
        }
        if (matched) {
            continue;
        }
        if (word[i] == U'n') {
            out += "ン";
            ++i;
        } else {
            return std::nullopt;
        }
    }
    return decode(out);
}

CodePoints latin_kana_cp(const CodePoints & word) {
    const CodePoints w = unicode::lower(word);
    if (const auto it = loans().find(encode(w)); it != loans().end()) {
        return decode(it->second);
    }
    if (w.size() > 1) {
        if (auto kana = romaji_kana_cp(w); kana.has_value() && !kana->empty()) {
            return *kana;
        }
    }
    std::string out;
    for (const char32_t c : w) {
        if (const char * name = letter_name(c)) {
            out += name;
        }
    }
    return decode(out);
}

struct JapaneseWord {
    CodePoints surface;
    std::optional<CodePoints> pron;  // engaged but empty: latin_kana spelled nothing
};

// JapaneseG2P._words: (surface, katakana reading) per MeCab word, punctuation removed.
std::vector<JapaneseWord> japanese_words(const MecabDictionary & dictionary, const CodePoints & text) {
    static const CodePoints strip_set = U"、。！？「」・〜~{}-";
    std::vector<JapaneseWord> out;
    for (const auto & word : mecab_tokenize(dictionary, encode(text))) {
        const CodePoints surface = decode(word.surface);
        std::optional<CodePoints> pron;
        if (word.pron.has_value() && !word.pron->empty() && *word.pron != "*") {
            pron = decode(*word.pron);
        } else if (is_kana(surface)) {
            pron = hira2kata(surface);
        }
        if (!pron.has_value() && unicode::is_alpha(surface) && !is_kana(surface) &&
            std::none_of(surface.begin(), surface.end(), unicode::is_cjk_named) && unicode::is_latin_only(surface)) {
            const CodePoints low = unicode::lower(surface);
            if (loans().count(encode(low)) != 0 || surface.size() <= 2 || romaji_kana_cp(low).has_value()) {
                pron = latin_kana_cp(surface);
            }
        }
        if (!pron.has_value()) {
            const size_t first = surface.find_first_not_of(strip_set);
            if (word.pos != MecabPos::Other || first == CodePoints::npos) {
                continue;
            }
        }
        if (pron.has_value() && !kana_units_cp(*pron).has_value() && word.pos == MecabPos::Symbol) {
            continue;
        }
        out.push_back(JapaneseWord{surface, pron});
    }
    return out;
}

// JapaneseG2P._from_next: the reading of fragment `frag` from the next chunk that starts with it.
std::optional<CodePoints> reading_from_next(const MecabDictionary & dictionary, const CodePoints & frag,
                                            const std::vector<std::string> & following) {
    for (size_t k = 0; k < following.size() && k < 3; ++k) {
        const CodePoints next = unicode::remove_all(decode(following[k]), U'*');
        if (!unicode::starts_with(next, frag)) {
            continue;
        }
        const auto words = japanese_words(dictionary, next);
        if (words.empty()) {
            return std::nullopt;
        }
        const auto & [surface, pron] = words.front();
        if (!pron.has_value() || pron->empty() || !unicode::starts_with(surface, frag)) {
            return std::nullopt;
        }
        if (surface == frag) {
            return pron;
        }
        const CodePoints tail = hira2kata(surface.substr(frag.size()));
        if (is_kana(tail) && unicode::ends_with(*pron, tail) && pron->size() > tail.size()) {
            return pron->substr(0, pron->size() - tail.size());
        }
        return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace

std::optional<Units> german_units(const GermanG2P & g2p, const std::string & word) {
    const CodePoints spoken = unicode::remove_all(decode(word), U'*');
    // speakable() would transliterate other scripts with anyascii, which is not ported.
    if (spoken.empty() || !unicode::is_latin_only(spoken)) {
        return std::nullopt;
    }
    Units phones;
    if (const auto entry = g2p.dictionary.find(encode(spoken))) {
        phones = split_units(*entry);
    } else {
        const auto parts = split_on(spoken, U'-');
        if (spoken.find(U'-') == CodePoints::npos || parts.size() < 2) {
            return std::nullopt;
        }
        for (const auto & part : parts) {
            const auto entry_part = g2p.dictionary.find(encode(part));
            if (!entry_part.has_value()) {
                return std::nullopt;
            }
            const auto units = split_units(*entry_part);
            phones.insert(phones.end(), units.begin(), units.end());
        }
    }
    Units units;
    for (const auto & p : phones) {
        if (g2p.drop.count(p) != 0) {
            continue;
        }
        const auto mapped = g2p.map.find(p);
        for (const auto & q : mapped != g2p.map.end() ? mapped->second : Units{p}) {
            if (!(g2p.collapse_repeats && !units.empty() && units.back() == q)) {
                units.push_back(q);
            }
        }
    }
    for (auto & u : units) {
        u = german_unit_name(u);
    }
    if (units.empty()) {
        return Units{"ə"};
    }
    return units;
}

std::optional<Units> korean_units(const std::string & word) {
    std::vector<Syllable> sy;
    for (const char32_t c : decode(word)) {
        if (c < 0xAC00 || c > 0xD7A3) {
            return std::nullopt;
        }
        const char32_t n = c - 0xAC00;
        sy.push_back(Syllable{kOnsets[n / 588], kVowels[(n % 588) / 28], kCodas[n % 28]});
    }
    if (sy.empty()) {
        return std::nullopt;
    }
    const size_t n = sy.size();
    const auto & aspirate = korean_aspirate();
    // 1. coda ㅎ (and ㄶ ㅀ)
    for (size_t i = 0; i < n; ++i) {
        const char32_t c = sy[i].coda;
        Syllable * next = i + 1 < n ? &sy[i + 1] : nullptr;
        if (c == U'ㅎ' || c == U'ㄶ' || c == U'ㅀ') {
            const char32_t keep = c == U'ㅎ' ? 0 : c == U'ㄶ' ? U'ㄴ' : U'ㄹ';
            if (next != nullptr && aspirate.count(next->onset) != 0) {
                next->onset = aspirate.at(next->onset);
                sy[i].coda = keep;
            } else if (next != nullptr && next->onset == U'ㅇ') {
                sy[i].coda = keep;
            } else if (next != nullptr && next->onset == U'ㅅ' && c == U'ㅎ') {
                next->onset = U'ㅆ';
                sy[i].coda = 0;
            } else if (next != nullptr && next->onset == U'ㄴ' && c == U'ㅎ') {
                sy[i].coda = U'ㄴ';
            }
        } else if (next != nullptr && next->onset == U'ㅎ' && in(c, U"ㄱㄷㅂㅈㄺㄼㄵ")) {
            const auto [first, last] = korean_split(c);
            next->onset = aspirate.at(last);
            sy[i].coda = first;
        }
    }
    // 2. linking and 3. palatalisation
    for (size_t i = 0; i + 1 < n; ++i) {
        const char32_t c = sy[i].coda;
        Syllable & next = sy[i + 1];
        if (c != 0 && c != U'ㅇ' && next.onset == U'ㅇ') {
            auto [first, last] = korean_split(c);
            if ((c == U'ㄷ' || c == U'ㅌ') && next.vowel == U'ㅣ') {
                last = c == U'ㄷ' ? U'ㅈ' : U'ㅊ';
            } else if (last == U'ㄷ' && next.vowel == U'ㅣ') {
                last = U'ㅈ';
            }
            sy[i].coda = first;
            next.onset = last;
        }
    }
    // 4. neutralisation
    std::vector<std::string> coda(n);
    std::vector<char32_t> onset(n);
    for (size_t i = 0; i < n; ++i) {
        coda[i] = sy[i].coda != 0 ? korean_neutral(sy[i].coda) : "";
        onset[i] = sy[i].onset;
    }
    // 5./6. nasalisation, ㄹ rules; 7. tensing
    const auto is_ktp = [](const std::string & c) { return c == "k" || c == "t" || c == "p"; };
    for (size_t i = 0; i + 1 < n; ++i) {
        std::string c = coda[i];
        char32_t o = onset[i + 1];
        if (o == U'ㄹ' && !c.empty() && c != "l" && c != "n") {
            onset[i + 1] = o = U'ㄴ';
            if (c == "k" || c == "p") {
                coda[i] = c = c == "k" ? "ŋ" : "m";
            }
        }
        if (is_ktp(c) && (o == U'ㄴ' || o == U'ㅁ')) {
            coda[i] = c == "k" ? "ŋ" : c == "t" ? "n" : "m";
        } else if (c == "n" && o == U'ㄹ') {
            coda[i] = "l";
        } else if (c == "l" && o == U'ㄴ') {
            onset[i + 1] = U'ㄹ';
        } else if (is_ktp(c) && korean_tense().count(o) != 0) {
            onset[i + 1] = korean_tense().at(o);
        }
    }
    static const std::map<std::string, std::string> voiced_lenis = {{"k", "ɡ"}, {"t", "d"}, {"p", "b"}, {"tɕ", "dʑ"}};
    Units out;
    for (size_t i = 0; i < n; ++i) {
        const char32_t o = onset[i];
        if (o == U'ㄹ' && i > 0 && coda[i - 1] == "l") {
            out.push_back("l");
        } else {
            std::string u = korean_onset_units().at(o);
            const bool prev_voiced = i > 0 && (coda[i - 1].empty() || coda[i - 1] == "n" || coda[i - 1] == "m" ||
                                               coda[i - 1] == "ŋ" || coda[i - 1] == "l");
            if (const auto it = voiced_lenis.find(u); it != voiced_lenis.end() && prev_voiced) {
                u = it->second;
            }
            if (!u.empty()) {
                out.push_back(u);
            }
        }
        Units vowel = korean_vowels().at(sy[i].vowel);
        if (sy[i].vowel == U'ㅢ' && (i > 0 || o != U'ㅇ')) {
            vowel = {"i"};
        }
        if ((o == U'ㅈ' || o == U'ㅉ' || o == U'ㅊ') && vowel.front() == "j") {
            vowel.erase(vowel.begin());
        }
        out.insert(out.end(), vowel.begin(), vowel.end());
        if (!coda[i].empty()) {
            out.push_back(coda[i]);
        }
    }
    return out;
}

std::optional<Units> ukrainian_units(const std::string & word) {
    CodePoints w = unicode::lower(decode(word));
    for (auto & c : w) {
        if (c == 0x02BC || c == 0x2019) {
            c = U'\'';
        }
    }
    static const CodePoints extra = U"іїєґ'-";
    if (w.empty() || std::any_of(w.begin(), w.end(), [](char32_t c) {
            return !((c >= U'а' && c <= U'я') || extra.find(c) != CodePoints::npos);
        })) {
        return std::nullopt;
    }
    w = unicode::remove_all(w, U'-');
    const auto replace_all = [](CodePoints & s, const CodePoints & from, const CodePoints & to) {
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != CodePoints::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all(w, U"ться", U"ЦЦа");
    replace_all(w, U"шся", U"ССа");
    static const std::map<char32_t, std::string> cons = {
        {U'б', "b"}, {U'в', "ʋ"}, {U'г', "ɦ"}, {U'ґ', "ɡ"}, {U'д', "d"}, {U'ж', "ʒ"}, {U'з', "z"}, {U'й', "j"},
        {U'к', "k"}, {U'л', "l"}, {U'м', "m"}, {U'н', "n"}, {U'п', "p"}, {U'р', "r"}, {U'с', "s"}, {U'т', "t"},
        {U'ф', "f"}, {U'х', "x"}, {U'ц', "ts"}, {U'ч', "tʃ"}, {U'ш', "ʃ"}, {U'щ', "ʃ tʃ"},
    };
    static const std::map<char32_t, std::string> vow = {
        {U'а', "a"}, {U'е', "ɛ"}, {U'и', "ɪ"}, {U'і', "i"}, {U'о', "o"}, {U'у', "u"}};
    static const std::map<char32_t, std::string> iot = {{U'я', "a"}, {U'ю', "u"}, {U'є', "ɛ"}, {U'ї', "i"}};
    struct Segment {
        std::string unit;
        bool consonant;
        bool soft = false;
    };
    std::vector<Segment> out;
    size_t i = 0;
    while (i < w.size()) {
        const char32_t c = w[i];
        const char32_t next = i + 1 < w.size() ? w[i + 1] : 0;
        if (c == U'Ц') {
            out.push_back({"ts", true, true});
        } else if (c == U'С') {
            out.push_back({"s", true});
        } else if (c == U'д' && (next == U'ж' || next == U'з')) {
            out.push_back({next == U'ж' ? "dʒ" : "d", true});
            if (next == U'з') {
                out.push_back({"z", true});
            }
            i += 2;
            continue;
        } else if (const auto k = cons.find(c); k != cons.end()) {
            for (const auto & u : split_units(k->second)) {
                out.push_back({u, true});
            }
        } else if (const auto v = vow.find(c); v != vow.end()) {
            if (c == U'і' && !out.empty() && out.back().consonant) {
                out.back().soft = true;
            }
            out.push_back({v->second, false});
        } else if (const auto io = iot.find(c); io != iot.end()) {
            const bool after_consonant = !out.empty() && out.back().consonant && (i == 0 || w[i - 1] != U'\'');
            if (c != U'ї' && after_consonant) {
                out.back().soft = true;
            } else {
                out.push_back({"j", false});
            }
            out.push_back({io->second, false});
        } else if (c == U'ь') {
            if (!out.empty() && out.back().consonant) {
                out.back().soft = true;
            }
        }
        ++i;
    }
    static const std::vector<std::string> softenable = {"d", "t", "z", "s", "ts", "l", "n", "r", "p", "b", "m", "ʋ", "f"};
    static const std::vector<std::string> dental = {"d", "t", "z", "s", "ts", "l", "n", "dz"};
    static const std::vector<std::string> vowels = {"a", "ɛ", "ɪ", "i", "o", "u"};
    const auto has = [](const std::vector<std::string> & set, const std::string & u) {
        return std::find(set.begin(), set.end(), u) != set.end();
    };
    Units units;
    for (const auto & seg : out) {
        units.push_back(seg.soft && has(softenable, seg.unit) ? seg.unit + "ʲ" : seg.unit);
    }
    static const std::string soft_mark = "ʲ";
    for (size_t k = units.size() >= 2 ? units.size() - 1 : 0; k-- > 0;) {
        const std::string & nxt = units[k + 1];
        const bool next_soft_dental = nxt.size() > soft_mark.size() &&
                                      nxt.compare(nxt.size() - soft_mark.size(), soft_mark.size(), soft_mark) == 0 &&
                                      has(dental, nxt.substr(0, nxt.size() - soft_mark.size()));
        if (units[k] != "l" && has(dental, units[k]) && next_soft_dental) {
            units[k] += soft_mark;
        }
    }
    for (size_t k = 0; k < units.size(); ++k) {
        if (units[k] == "ʋ" && k > 0 && has(vowels, units[k - 1]) && (k + 1 == units.size() || !has(vowels, units[k + 1]))) {
            units[k] = "w";
        }
    }
    units.erase(std::remove(units.begin(), units.end(), std::string()), units.end());
    if (units.empty()) {
        return std::nullopt;
    }
    return units;
}

std::optional<Units> kana_units(const std::string & kana) {
    return kana_units_cp(decode(kana));
}

std::optional<std::string> romaji_kana(const std::string & word) {
    const auto kana = romaji_kana_cp(decode(word));
    return kana.has_value() ? std::optional<std::string>(encode(*kana)) : std::nullopt;
}

std::string latin_kana(const std::string & word) {
    return encode(latin_kana_cp(decode(word)));
}

std::vector<std::pair<std::string, std::optional<Units>>> japanese_chunk(
    const MecabDictionary & dictionary,
    const std::string & chunk,
    const std::vector<std::string> & following) {
    const CodePoints raw = decode(chunk);
    const bool fragment = !raw.empty() && raw.back() == U'*';
    const auto words = japanese_words(dictionary, unicode::remove_all(raw, U'*'));
    std::vector<std::pair<std::string, std::optional<Units>>> out;
    for (size_t i = 0; i < words.size(); ++i) {
        const auto & surface = words[i].surface;
        std::optional<CodePoints> pron = words[i].pron;
        if (!pron.has_value() && fragment && i + 1 == words.size()) {
            pron = reading_from_next(dictionary, surface, following);
        }
        if (!pron.has_value()) {
            out.emplace_back(encode(surface), std::nullopt);
            continue;
        }
        out.emplace_back(encode(surface) + "_" + encode(hira2kata(*pron)), kana_units_cp(*pron));
    }
    if (fragment && !out.empty()) {
        out.back().first += "*";
    }
    return out;
}

}  // namespace engine::community_models::nyra_forced_aligner
