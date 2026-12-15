#pragma once

#include "engine/community_models/fusealign/model.h"
#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/runtime/session_base.h"

#include <memory>
#include <string>

namespace engine::community_models::fusealign {

// Offline word alignment: one audio clip and its transcript per request, aligned in one forward.
class FuseAlignSession final
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession {
public:
    FuseAlignSession(
        runtime::TaskSpec task,
        runtime::SessionOptions options,
        std::shared_ptr<const FuseAlignAssets> assets,
        std::shared_ptr<const engine::model_spec::ModelContract> contract);
    ~FuseAlignSession() override;

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const FuseAlignAssets> assets_;
    std::shared_ptr<const engine::model_spec::ModelContract> contract_;
    std::unique_ptr<FuseAlignRuntime> runtime_;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_fusealign_loader();

}  // namespace engine::community_models::fusealign
