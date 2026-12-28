// GPU provider registration: the factory that loads the model.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/clef_2_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/clef_2/probe.hpp"
#include "src/models/clef_2/runner.hpp"

void clef_2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_clef_2::kProvider_clef_2);
  registry.AddDecisionProvider(
      {.id = "clef-2",
       .probe = &gufo::models::clef_2::Probe,
       .create = &gufo::models::clef_2::CreateRunner,
       .default_context_tokens = gufo::models::clef_2::kDefaultContext});
}
