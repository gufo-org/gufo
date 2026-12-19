#include "src/platform/os/program_path.hpp"

#include <system_error>

namespace gufo::platform {

std::filesystem::path ProgramPath(const std::filesystem::path& image,
                                  std::string_view invocation) {
  const auto name = image.filename().string();
  const bool loader = name.starts_with("ld-linux") ||
                      name.starts_with("ld-musl") || name == "ld.so";
  if (!loader || invocation.empty())
    return image;
  std::error_code ec;
  auto program =
      std::filesystem::absolute(std::filesystem::path(invocation), ec);
  return ec ? image : program.lexically_normal();
}

std::optional<std::filesystem::path> InstalledData(
    const std::filesystem::path& executable, std::string_view relative) {
  auto path = executable.parent_path().parent_path() / "share" / "gufo" /
              std::filesystem::path(relative);
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec))
    return path;
  return std::nullopt;
}

}  // namespace gufo::platform
