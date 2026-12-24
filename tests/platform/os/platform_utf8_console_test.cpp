#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

#include "src/platform/os/utf8_console.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using gufo::platform::Utf8Console;

// Active under NDEBUG. The console process shows nothing, so its exit status
// is the line too.
void Require(bool ok, const char* condition, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, condition);
    std::_Exit(line);
  }
}
#define CHECK(condition) \
  Require(static_cast<bool>(condition), #condition, __LINE__)

#if defined(_WIN32)

HANDLE Open(const wchar_t* name, DWORD standard) {
  const HANDLE handle = CreateFileW(name, GENERIC_READ | GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                    OPEN_EXISTING, 0, nullptr);
  CHECK(handle != INVALID_HANDLE_VALUE);
  CHECK(SetStdHandle(standard, handle));
  return handle;
}

/// The first `units` cells of a row of the console.
std::wstring Row(HANDLE console, SHORT row, DWORD units) {
  std::wstring text(units, L'\0');
  DWORD read = 0;
  CHECK(ReadConsoleOutputCharacterW(console, text.data(), units, {0, row},
                                    &read));
  text.resize(read);
  return text;
}

void Type(HANDLE console, std::wstring_view text) {
  for (const wchar_t unit : text) {
    INPUT_RECORD key{};
    key.EventType = KEY_EVENT;
    key.Event.KeyEvent.bKeyDown = TRUE;
    key.Event.KeyEvent.wRepeatCount = 1;
    key.Event.KeyEvent.uChar.UnicodeChar = unit;
    DWORD written = 0;
    CHECK(WriteConsoleInputW(console, &key, 1, &written) && written == 1);
  }
}

/// Runs in a process with a console of its own.
int TestConsole() {
  const HANDLE input = Open(L"CONIN$", STD_INPUT_HANDLE);
  const HANDLE output = Open(L"CONOUT$", STD_OUTPUT_HANDLE);
  CHECK(SetStdHandle(STD_ERROR_HANDLE, output));
  // This code page has neither the euro sign nor the emoji.
  CHECK(SetConsoleCP(437) && SetConsoleOutputCP(437));
  auto* const buffer = std::cout.rdbuf();
  {
    const Utf8Console console;
    CHECK(std::cout.rdbuf() != buffer);
    // A model writes a character with several tokens.
    for (const std::string_view piece :
         {"caff\xC3", "\xA8 \xE2", "\x82", "\xAC\n", "cut \xE2\x82", "x\n"})
      std::cout << piece << std::flush;
    std::cerr << "path \xC3\xA9\n";
    CHECK(std::cout.good() && std::cerr.good());
    CHECK(Row(output, 0, 6) == L"caffè ");
    CHECK(Row(output, 0, 7).back() == L'€');
    CHECK(Row(output, 1, 6) == L"cut �x");
    CHECK(Row(output, 2, 6) == L"path é");

    std::string line;
    Type(input, L"caffè \xD83D\xDC15\r\rlast\r\x1A\r");
    CHECK(std::getline(std::cin, line));
    CHECK(line == "caff\xC3\xA8 \xF0\x9F\x90\x95");
    CHECK(std::getline(std::cin, line) && line.empty());
    CHECK(std::getline(std::cin, line) && line == "last");
    CHECK(!std::getline(std::cin, line) && std::cin.eof());
  }
  CHECK(std::cout.rdbuf() == buffer);
  CHECK(GetConsoleCP() == 437 && GetConsoleOutputCP() == 437);
  return 0;
}

int TestWindows() {
  Open(L"NUL", STD_OUTPUT_HANDLE);
  auto* const buffer = std::cout.rdbuf();
  {
    const Utf8Console console;
    CHECK(std::cout.rdbuf() == buffer);
  }

  std::wstring line = GetCommandLineW();
  line += L" console";
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  PROCESS_INFORMATION process{};
  CHECK(CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE,
                       CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process));
  CHECK(WaitForSingleObject(process.hProcess, 60'000) == WAIT_OBJECT_0);
  DWORD status = 0;
  CHECK(GetExitCodeProcess(process.hProcess, &status));
  if (status != 0)
    std::fprintf(stderr, "FAIL line %lu, with a console\n", status);
  return status == 0 ? 0 : 1;
}

#endif

}  // namespace

int main(int argc, char**) {
#if defined(_WIN32)
  return argc > 1 ? TestConsole() : TestWindows();
#else
  CHECK(argc == 1);
  auto* const buffer = std::cout.rdbuf();
  const Utf8Console console;
  CHECK(std::cout.rdbuf() == buffer);
  return 0;
#endif
}
