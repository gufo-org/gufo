#include "src/ext/text_tp.hpp"

#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace gufo::ext::experimental {
namespace {

std::mutex& FactoryMutex() {
  static std::mutex mutex;
  return mutex;
}

std::map<std::string, TpTextRunnerFactory, std::less<>>& Factories() {
  static std::map<std::string, TpTextRunnerFactory, std::less<>> factories;
  return factories;
}

}  // namespace

void RegisterTpTextRunnerFactory(std::string provider_id,
                                 TpTextRunnerFactory factory) {
  const std::lock_guard lock(FactoryMutex());
  Factories().insert_or_assign(std::move(provider_id), factory);
}

TpTextRunnerFactory FindTpTextRunnerFactory(std::string_view provider_id) {
  const std::lock_guard lock(FactoryMutex());
  const auto& factories = Factories();
  const auto found = factories.find(provider_id);
  return found != factories.end() ? found->second : nullptr;
}

}  // namespace gufo::ext::experimental
