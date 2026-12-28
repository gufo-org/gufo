// Host-side registration (no GPU code): a provider without a factory, so that
// diagnostics and probes work on machines without a GPU. The GPU provider
// (provider.cpp) registers the factory.
#include <gufo/ext/decision.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/clef_2/probe.hpp"

void clef_2_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  registry.AddDecisionProvider(
      {.id = "clef-2", .probe = &gufo::models::clef_2::Probe});
#else
  (void)registry;
#endif
}
