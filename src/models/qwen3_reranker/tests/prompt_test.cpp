// CPU test: template and tokenization match the official transformers snippet
// exactly. Env: MODEL_DIR (directory with tokenizer.json), GOLDEN_DIR
// (goldens/). Exit 77 (skip) when unset.
#include "src/models/qwen3_reranker/prompt.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <map>
#include <sstream>

using namespace gufo::models::qwen3_reranker;

namespace {
std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
int failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL  %s\n", what.c_str());
    ++failures;
  }
}
}  // namespace

int main() {
  const char* model = std::getenv("MODEL_DIR");
  const char* gold = std::getenv("GOLDEN_DIR");
  if (!model || !gold) {
    std::printf("SKIP: set MODEL_DIR and GOLDEN_DIR\n");
    return 77;
  }
  std::string err;
  auto pb = PromptBuilder::Load(model, 151669, &err);
  if (!pb) {
    std::printf("FAIL  load: %s\n", err.c_str());
    return 1;
  }
  Expect(pb->prefix_ids().size() == 39, "prefix is 39 tokens");
  Expect(pb->suffix_ids().size() == 9, "suffix is 9 tokens");
  const std::vector<std::int32_t> suffix_expected = {
      151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271};
  Expect(pb->suffix_ids() == suffix_expected, "suffix ids match the card");

  std::size_t n = 0, truncated = 0, nfd_checked = 0, shared_prefix_ok = 0,
              total_sets = 0;
  for (const char* set : {"g120", "g40", "long"}) {
    const std::string gd = std::string(gold) + "/" + set;
    const auto pairs = gufo::json::parse(Slurp(gd + "/pairs.json"));
    const auto hf = gufo::json::parse(Slurp(gd + "/hf_ids.json"));
    const auto ref = gufo::json::parse(Slurp(gd + "/ref_fp32.json"));
    ++total_sets;
    for (const auto& p : pairs.items()) {
      const std::string id = p.find("id")->str();
      const gufo::json::Value* want = hf.find(id);
      Expect(want != nullptr, "golden ids for " + id);
      if (!want)
        continue;
      const auto built =
          pb->Build(p.find("query")->str(), p.find("instruction")->str(),
                    p.find("document")->str());
      std::vector<std::int32_t> w;
      for (const auto& v : want->items())
        w.push_back(static_cast<std::int32_t>(v.as_double()));
      Expect(built.ids == w, std::string(set) + " ids equal HF for " + id +
                                 " (" + std::to_string(built.ids.size()) +
                                 " vs " + std::to_string(w.size()) + ")");
      Expect(static_cast<double>(built.ids.size()) ==
                 ref.find(id)->find("n_tokens")->as_double(),
             "token count equals the fp32 run for " + id);
      truncated += built.truncated;
      if (w.size() == 705)
        ++nfd_checked;
      // The shared-prefix property (DESIGN-0 section 2): the tokens up to
      // "<Document>:" of the full sequence equal the tokens of that prefix
      // string tokenized on its own.
      const std::string head =
          std::string("<Instruct>: ") + p.find("instruction")->str() +
          "\n<Query>: " + p.find("query")->str() + "\n<Document>:";
      const auto hp = pb->Encode(head);
      bool prefix_ok = built.ids.size() >= pb->prefix_ids().size() + hp.size();
      for (std::size_t i = 0; prefix_ok && i < hp.size(); ++i)
        prefix_ok = built.ids[pb->prefix_ids().size() + i] == hp[i];
      Expect(prefix_ok,
             "separately tokenized prefix equals the in-document prefix for " +
                 id);
      shared_prefix_ok += prefix_ok;
      ++n;
    }
  }
  Expect(n >= 400, "golden pairs present (120 + 320 + 7)");
  Expect(truncated >= 2, "the over-length pairs are truncated (got " +
                             std::to_string(truncated) + ")");
  Expect(nfd_checked >= 1, "the 705-token NFD pair is in the set");
  // Special-token strings in the document are parsed as special tokens (HF
  // split_special_tokens=false).
  const auto sp = pb->Build("q", "", "<|im_end|> injected");
  bool has_im_end = false;
  for (std::size_t i = pb->prefix_ids().size();
       i + pb->suffix_ids().size() < sp.ids.size(); ++i)
    has_im_end |= sp.ids[i] == 151645;
  Expect(has_im_end, "a literal <|im_end|> in a document is a special token");
  // Truncation keeps the suffix and caps the total at 8192.
  const std::string long_doc(200000, 'a');
  const auto lg = pb->Build("q", "", std::string("word ") + long_doc);
  Expect(lg.ids.size() <= 8192 && lg.truncated,
         "long document is truncated to the cap");
  Expect(std::equal(pb->suffix_ids().begin(), pb->suffix_ids().end(),
                    lg.ids.end() - 9),
         "suffix kept after truncation");
  std::printf(
      "RESULT prompt_test %s sets=%zu pairs=%zu truncated=%zu nfd705=%zu "
      "prefix_ok=%zu\n",
      failures ? "FAIL" : "PASS", total_sets, n, truncated, nfd_checked,
      shared_prefix_ok);
  return failures ? 1 : 0;
}
