// Manual parity probe: the aligner's word keys and pronunciations per transcript line, for comparison with the
// reference Pronouncer (nyra_align.lang.Pronouncer) over the same text.
//
//   nyra_forced_aligner_pronounce_probe <package dir or .gguf> <language> <transcripts.txt> <out.jsonl>
//
// One input line per transcript; one output line per transcript:
//   {"text": ..., "words": [[key, original, [[unit, ...], ...]], ...], "skipped": [original, ...]}

#include "engine/community_models/nyra_forced_aligner/model.h"
#include "engine/community_models/nyra_forced_aligner/text.h"
#include "engine/framework/io/json.h"

#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>

namespace nfa = engine::community_models::nyra_forced_aligner;
namespace json = engine::io::json;

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <package> <language> <transcripts.txt> <out.jsonl>\n", argv[0]);
        return 2;
    }
    try {
        const auto assets = nfa::load_nyra_forced_aligner_assets(argv[1]);
        const auto model = nfa::load_language_model(*assets, argv[2]);
        std::ifstream in(argv[3], std::ios::binary);
        std::ofstream out(argv[4], std::ios::binary);
        if (!in || !out) {
            throw std::runtime_error("cannot open the transcript or output file");
        }
        std::string line;
        size_t lines = 0;
        size_t words = 0;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            const auto tokens = nfa::tokenize_transcript(*model, line);
            std::string record = "{\"text\": " + json::stringify_string(line) + ", \"words\": [";
            for (size_t i = 0; i < tokens.tokens.size(); ++i) {
                const auto & token = tokens.tokens[i];
                record += (i ? ", [" : "[") + json::stringify_string(token.word) + ", " +
                          json::stringify_string(token.original) + ", [";
                for (size_t p = 0; p < token.prons.size(); ++p) {
                    record += p ? ", [" : "[";
                    for (size_t u = 0; u < token.prons[p].size(); ++u) {
                        record += (u ? ", " : "") + json::stringify_string(token.prons[p][u]);
                    }
                    record += "]";
                }
                record += "]]";
            }
            record += "], \"skipped\": [";
            for (size_t i = 0; i < tokens.skipped.size(); ++i) {
                record += (i ? ", " : "") + json::stringify_string(tokens.skipped[i]);
            }
            out << record << "]}\n";
            ++lines;
            words += tokens.tokens.size();
        }
        std::cout << argv[2] << ": " << lines << " transcripts, " << words << " words\n";
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "nyra_forced_aligner_pronounce_probe: %s\n", error.what());
        return 1;
    }
}
