#ifndef GUFO_TESTS_SUPPORT_SELF_COMMAND_HPP_
#define GUFO_TESTS_SUPPORT_SELF_COMMAND_HPP_

#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

namespace gufo::testing {

/// The command that started this process up to its program, without the
/// program's arguments, for a test that starts itself again. A bundled test
/// runs as `ld.so --library-path ... <test>` (tools/ci/linux_artifact.py) and
/// cannot run without that loader; /proc/self/cmdline still holds the loader's
/// own arguments ahead of argv. Empty when the command cannot be read.
inline std::vector<std::string> SelfCommand(int argc) {
  std::ifstream input("/proc/self/cmdline", std::ios::binary);
  std::vector<std::string> words;
  for (std::string word; std::getline(input, word, '\0');)
    words.push_back(word);
  if (argc < 1 || words.size() < static_cast<std::size_t>(argc))
    return {};
  words.resize(words.size() - static_cast<std::size_t>(argc) + 1);
  return words;
}

}  // namespace gufo::testing

#endif  // GUFO_TESTS_SUPPORT_SELF_COMMAND_HPP_
