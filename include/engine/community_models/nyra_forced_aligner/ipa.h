#pragma once

#include <string>
#include <vector>

namespace engine::community_models::nyra_forced_aligner {

// lang/ipa.py nearest(): the closest unit(s) of `inventory` (sorted) for an
// IPA unit the model does not have. One unit if it is close or the token is a
// single segment, else one unit per segment; [] for glottal sounds in a
// language without any and for tokens without IPA symbols.
std::vector<std::string> nearest_units(const std::string & token, const std::vector<std::string> & inventory);

}  // namespace engine::community_models::nyra_forced_aligner
