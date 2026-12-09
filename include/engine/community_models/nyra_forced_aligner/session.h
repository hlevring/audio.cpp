#pragma once

#include "engine/community_models/nyra_forced_aligner/frontend.h"
#include "engine/community_models/nyra_forced_aligner/model.h"
#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/runtime/session_base.h"

#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace engine::community_models::nyra_forced_aligner {

class NyraForcedAlignerSession final
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession {
public:
    NyraForcedAlignerSession(
        runtime::TaskSpec task,
        runtime::SessionOptions options,
        std::shared_ptr<const NyraForcedAlignerAssets> assets,
        std::shared_ptr<const engine::model_spec::ModelContract> contract);

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    std::shared_ptr<const LanguageModel> language_model(const std::string & language);

    runtime::TaskSpec task_;
    std::shared_ptr<const NyraForcedAlignerAssets> assets_;
    std::shared_ptr<const engine::model_spec::ModelContract> contract_;
    std::unique_ptr<BackboneFrontend> frontend_;
    std::mutex languages_mutex_;
    std::map<std::string, std::shared_ptr<const LanguageModel>> languages_;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_nyra_forced_aligner_loader();

}  // namespace engine::community_models::nyra_forced_aligner
