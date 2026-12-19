// nemochonk_nano_tokenize GGUF TEXT_FILE [--no-special]
// Prints the ids of the file's text (one per line), as llama-tokenize
// --ids --no-bos prints them, for byte comparison.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s GGUF TEXT [--no-special]\n", argv[0]);
    return 2;
  }
  const bool special = !(argc > 3 && std::string(argv[3]) == "--no-special");
  std::string err;
  const auto tok = nemochonk::text::Tokenizer::CreateFromGguf(argv[1], &err);
  if (!tok) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::ifstream in(argv[2], std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  const auto ids = tok->Encode(ss.str(), special);
  for (const auto id : ids)
    std::printf("%u\n", id);
  // Round trip.
  if (tok->Decode(ids) != ss.str())
    std::fprintf(stderr, "decode mismatch\n");
  return 0;
}
