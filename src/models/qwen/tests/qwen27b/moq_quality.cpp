// Mixture of Quants quality measurement against the 8-bit model.
//
// Every document is teacher-forced through the 8-bit model in verification
// chunks, whose rows are byte-equal to decode, and through a candidate. Each
// row then reports the KL divergence of the candidate's next-token
// distribution from the 8-bit one over the whole vocabulary, both top-1
// tokens and the label's log-probability. One model is resident at a time:
// the 8-bit logits go to a file first (vocabulary x 4 bytes a row).
//
//   qwen27b_moq_quality reference Q8.gguf DOCS LOGITS
//   qwen27b_moq_quality planes Q4.gguf Q8.gguf DOCS LOGITS OUT
//       The candidate is the --moq model read two ways: the base plane alone
//       and base + residual, also through verification chunks, with the base
//       margin of each row: the data to choose a threshold from.
//   qwen27b_moq_quality served Q4.gguf Q8.gguf DOCS LOGITS OUT [THRESHOLD]
//       The candidate decodes token by token as a request decoding alone is
//       served: the 4-bit model as it is, or with THRESHOLD the --moq model
//       with its gate active (each row also says whether it was recomputed).
//   qwen27b_moq_quality blocks Q4.gguf Q8.gguf DOCS LOGITS OUT ROWS THRESHOLD
//       The --moq model serves verification chunks of ROWS tokens, as with a
//       draft the target keeps agreeing with.
//   qwen27b_moq_quality timing MODEL.gguf [Q8.gguf]
//       Milliseconds per pass by width (with Q8.gguf, the --moq model's).
//
// DOCS has one document per line: `id split prompt_tokens n t0 ... tn-1`.
// The prompt is prefilled; rows cover the tokens after it (at most
// GUFO_MOQ_MAX_ROWS per document, default all). Output is a TSV, one row per
// predicted token.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace {
using Token = gufo::tokenization::TokenId;
using Executor = gufo::hip::QwenGpuExecutor;
using Model = gufo::hip::QwenGpuModel;

constexpr std::uint32_t kContext = 8192;
constexpr std::size_t kChunk = 64;

struct Doc {
  std::string id;
  std::string split;
  std::size_t prompt{0};
  std::vector<Token> tokens;
};

std::vector<Doc> ReadDocs(const char* path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error(std::string("cannot read ") + path);
  std::vector<Doc> docs;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream fields(line);
    Doc doc;
    std::size_t n = 0;
    if (!(fields >> doc.id >> doc.split >> doc.prompt >> n))
      continue;
    doc.tokens.resize(n);
    for (auto& t : doc.tokens)
      fields >> t;
    if (doc.prompt == 0 || doc.prompt >= n || n > kContext)
      throw std::runtime_error("bad document " + doc.id);
    docs.push_back(std::move(doc));
  }
  return docs;
}

std::shared_ptr<const gufo::core::GgufReader> Open(const char* path) {
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(path, &error);
  if (!reader)
    throw std::runtime_error(error);
  return reader;
}

std::shared_ptr<const Model> LoadMoq(const char* q4, const char* q8,
                                     float threshold) {
  std::string error;
  const auto reference = Open(q8);
  auto model = Model::CreateFromGguf(
      Open(q4), &error, {},
      gufo::hip::QwenMixtureOfQuants{.enabled = true, .threshold = threshold},
      reference.get());
  if (!model)
    throw std::runtime_error(error);
  return model;
}

std::shared_ptr<const Model> LoadPlain(const char* path) {
  std::string error;
  auto model = Model::CreateFromGguf(Open(path), &error);
  if (!model)
    throw std::runtime_error(error);
  return model;
}

std::unique_ptr<Executor> Make(const std::shared_ptr<const Model>& model) {
  std::string error;
  auto executor = Executor::Create(model, &error, kContext);
  if (!executor)
    throw std::runtime_error(error);
  return executor;
}

// A row of logits as log-probabilities (double), with its top two.
struct Row {
  std::vector<double> logp;
  std::size_t top1{0};
  double margin{0};  // p1 - p2

  void Set(std::span<const float> logits) {
    logp.resize(logits.size());
    double l1 = -INFINITY, l2 = -INFINITY;
    std::size_t i1 = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const double v = logits[i];
      if (v > l1) {
        l2 = l1;
        l1 = v;
        i1 = i;
      } else if (v > l2) {
        l2 = v;
      }
    }
    double z = 0;
    for (const float v : logits)
      z += std::exp(static_cast<double>(v) - l1);
    const double lse = l1 + std::log(z);
    for (std::size_t i = 0; i < logits.size(); ++i)
      logp[i] = static_cast<double>(logits[i]) - lse;
    top1 = i1;
    margin = (1.0 - std::exp(l2 - l1)) / z;
  }
};

double Kl(const Row& p, const Row& q) {
  double kl = 0;
  for (std::size_t i = 0; i < p.logp.size(); ++i)
    kl += std::exp(p.logp[i]) * (p.logp[i] - q.logp[i]);
  return std::max(kl, 0.0);
}

// GUFO_MOQ_SPLIT limits planes, served and blocks to one split's documents.
bool Selected(const Doc& doc) {
  const char* v = std::getenv("GUFO_MOQ_SPLIT");
  return v == nullptr || doc.split == v;
}

std::size_t MaxRows() {
  const char* v = std::getenv("GUFO_MOQ_MAX_ROWS");
  return v != nullptr ? std::strtoull(v, nullptr, 10)
                      : std::numeric_limits<std::size_t>::max();
}

// Teacher-forces `doc` through `executor`: the prompt is prefilled, then the
// rows are verification chunks. Calls `row(t, logits)` for each predicted
// token index t, in order.
template<typename F>
void ForceChunks(Executor& executor, const Doc& doc, std::size_t end, F&& row) {
  executor.Reset();
  (void)executor.ForwardPromptBatch(std::span(doc.tokens).first(doc.prompt));
  row(doc.prompt, executor.CopyLastLogits());
  const std::size_t vocab = executor.GetConfig().vocab_size;
  for (std::size_t pos = doc.prompt; pos + 1 < end; pos += kChunk) {
    const std::size_t n = std::min(kChunk, end - 1 - pos);
    executor.SaveState(static_cast<std::uint32_t>(pos));
    (void)executor.ForwardVerificationChunk(
        std::span(doc.tokens).subspan(pos, n), static_cast<std::uint32_t>(pos),
        true);
    const auto logits = executor.GetVerificationLogits();
    for (std::size_t j = 0; j < n; ++j)
      row(pos + j + 1, logits.subspan(j * vocab, vocab));
    executor.FinishVerification();
  }
}

std::size_t End(const Doc& doc, std::size_t max_rows) {
  return doc.prompt + std::min(doc.tokens.size() - doc.prompt, max_rows);
}

void Reference(const char* q8, const std::vector<Doc>& docs, const char* path) {
  std::ofstream out(path, std::ios::binary);
  auto executor = Make(LoadPlain(q8));
  const std::size_t max_rows = MaxRows();
  for (const auto& doc : docs) {
    ForceChunks(*executor, doc, End(doc, max_rows), [&](std::size_t, auto row) {
      out.write(reinterpret_cast<const char*>(row.data()),
                static_cast<std::streamsize>(row.size_bytes()));
    });
    if (!out.flush())
      throw std::runtime_error("cannot write the reference logits");
    std::cerr << "reference " << doc.id << '\n';
  }
}

// The reference logits, read back in the order they were written.
class ReferenceRows {
public:
  ReferenceRows(const char* path, std::size_t vocab,
                const std::vector<Doc>& docs, std::size_t max_rows)
      : in_(path, std::ios::binary | std::ios::ate), logits_(vocab) {
    std::size_t rows = 0;
    for (const auto& doc : docs)
      rows += End(doc, max_rows) - doc.prompt;
    if (!in_ ||
        static_cast<std::size_t>(in_.tellg()) != rows * vocab * sizeof(float))
      throw std::runtime_error("the reference logits are of other documents");
    in_.seekg(0);
  }
  void Skip(std::size_t rows) {
    in_.seekg(
        static_cast<std::streamoff>(rows * logits_.size() * sizeof(float)),
        std::ios::cur);
  }
  const Row& Next() {
    if (!in_.read(reinterpret_cast<char*>(logits_.data()),
                  static_cast<std::streamsize>(logits_.size() * sizeof(float))))
      throw std::runtime_error("cannot read the reference logits");
    row_.Set(logits_);
    return row_;
  }

private:
  std::ifstream in_;
  std::vector<float> logits_;
  Row row_;
};

void Planes(const char* q4, const char* q8, const std::vector<Doc>& docs,
            const char* logits_path, std::ofstream& out) {
  auto moq = Make(LoadMoq(q4, q8, 0.0F));
  const std::size_t max_rows = MaxRows();
  ReferenceRows reference(logits_path, moq->GetConfig().vocab_size, docs,
                          max_rows);
  out << "doc\tsplit\tt\tlabel\tq8_top1\tq8_margin\tbase_top1\tbase_margin\t"
         "full_top1\tkl_base\tkl_full\tlp_q8\tlp_base\tlp_full\n";
  for (const auto& doc : docs) {
    const std::size_t end = End(doc, max_rows);
    if (!Selected(doc)) {
      reference.Skip(end - doc.prompt);
      continue;
    }
    std::vector<std::vector<float>> base(end - doc.prompt);
    moq->SetMoqThreshold(0.0F);  // base plane only
    ForceChunks(*moq, doc, end, [&](std::size_t t, auto logits) {
      base[t - doc.prompt].assign(logits.begin(), logits.end());
    });
    moq->SetMoqThreshold(1.0F);  // every chunk on base + residual
    Row full, b;
    ForceChunks(*moq, doc, end, [&](std::size_t t, auto logits) {
      full.Set(logits);
      b.Set(base[t - doc.prompt]);
      const Row& r = reference.Next();
      if (t == doc.prompt)
        return;  // the prompt's own row: prefill reads both planes
      const Token label = doc.tokens[t];
      out << doc.id << '\t' << doc.split << '\t' << t << '\t' << label << '\t'
          << r.top1 << '\t' << r.margin << '\t' << b.top1 << '\t' << b.margin
          << '\t' << full.top1 << '\t' << Kl(r, b) << '\t' << Kl(r, full)
          << '\t' << r.logp[label] << '\t' << b.logp[label] << '\t'
          << full.logp[label] << '\n';
    });
    out.flush();
    std::cerr << "planes " << doc.id << " rows " << end - doc.prompt << '\n';
  }
}

void Served(const char* q4, const char* q8, const std::vector<Doc>& docs,
            const char* logits_path, std::ofstream& out, bool moq,
            float threshold) {
  auto candidate = Make(moq ? LoadMoq(q4, q8, threshold) : LoadPlain(q4));
  const std::size_t max_rows = MaxRows();
  ReferenceRows reference(logits_path, candidate->GetConfig().vocab_size, docs,
                          max_rows);
  out << "doc\tsplit\tt\tlabel\tq8_top1\tcand_top1\tkl\trecomputed\t"
         "base_margin\tlp_q8\tlp_cand\n";
  for (const auto& doc : docs) {
    const std::size_t end = End(doc, max_rows);
    if (!Selected(doc)) {
      reference.Skip(end - doc.prompt);
      continue;
    }
    candidate->Reset();
    (void)candidate->ForwardPromptBatch(
        std::span(doc.tokens).first(doc.prompt));
    Row row;
    for (std::size_t t = doc.prompt; t < end; ++t) {
      bool recomputed = false;
      float base_margin = -1.0F;  // the prompt's own row is not gated
      if (t > doc.prompt) {
        (void)candidate->ForwardToken(doc.tokens[t - 1],
                                      static_cast<std::uint32_t>(t - 1));
        if (moq) {
          recomputed = candidate->GetMoqCounters().last_recomputed;
          base_margin = candidate->GetMoqCounters().last_margin;
        }
      }
      row.Set(candidate->CopyLastLogits());
      const Row& r = reference.Next();
      const Token label = doc.tokens[t];
      out << doc.id << '\t' << doc.split << '\t' << t << '\t' << label << '\t'
          << r.top1 << '\t' << row.top1 << '\t' << Kl(r, row) << '\t'
          << recomputed << '\t' << base_margin << '\t' << r.logp[label] << '\t'
          << row.logp[label] << '\n';
    }
    out.flush();
    std::cerr << "served " << doc.id << " rows " << end - doc.prompt << '\n';
  }
}
// Serves each document as speculative decoding does under a draft that keeps
// proposing the document: verification chunks of `width` rows through the
// real gate, committing the rows each one lets the caller serve.
void Blocks(const char* q4, const char* q8, const std::vector<Doc>& docs,
            const char* logits_path, std::ofstream& out, std::size_t width,
            float threshold) {
  auto moq = Make(LoadMoq(q4, q8, threshold));
  moq->SetMoqThreshold(threshold);
  moq->SetMoqGateAllRows(true);
  const std::size_t vocab = moq->GetConfig().vocab_size;
  const std::size_t max_rows = MaxRows();
  ReferenceRows reference(logits_path, vocab, docs, max_rows);
  out << "doc\tsplit\tt\tlabel\tq8_top1\tcand_top1\tkl\trecomputed\t"
         "base_margin\tlp_q8\tlp_cand\n";
  Row row;
  for (const auto& doc : docs) {
    const std::size_t end = End(doc, max_rows);
    if (!Selected(doc)) {
      reference.Skip(end - doc.prompt);
      continue;
    }
    moq->Reset();
    (void)moq->ForwardPromptBatch(std::span(doc.tokens).first(doc.prompt));
    reference.Skip(1);
    for (std::size_t pos = doc.prompt; pos + 1 < end;) {
      const auto start = static_cast<std::uint32_t>(pos);
      const auto chunk =
          std::span(doc.tokens).subspan(pos, std::min(width, end - 1 - pos));
      moq->SaveState(start);
      (void)moq->ForwardVerificationChunk(chunk, start, true);
      const std::size_t limit = moq->VerificationServedRows();
      const std::size_t served = limit == 0 ? chunk.size() : limit;
      const bool full = moq->GetMoqCounters().last_recomputed;
      const auto logits = moq->GetVerificationLogits();
      for (std::size_t j = 0; j < served; ++j) {
        row.Set(logits.subspan(j * vocab, vocab));
        const Row& r = reference.Next();
        const std::size_t t = pos + j + 1;
        const Token label = doc.tokens[t];
        out << doc.id << '\t' << doc.split << '\t' << t << '\t' << label << '\t'
            << r.top1 << '\t' << row.top1 << '\t' << Kl(r, row) << '\t' << full
            << "\t-1\t" << r.logp[label] << '\t' << row.logp[label] << '\n';
      }
      moq->FinishVerification();
      if (served < chunk.size()) {
        moq->RestoreState();
        moq->CommitVerificationChunk(chunk.first(served), start);
        moq->FinishVerification();
      }
      pos += served;
    }
    out.flush();
    const auto& counts = moq->GetMoqCounters();
    std::cerr << "blocks " << doc.id << " full " << counts.recomputed << '/'
              << counts.steps << '\n';
  }
}

// Milliseconds per pass of `width` rows on the base and on base + residual.
void Timing(Executor& executor, const char* name) {
  std::vector<Token> tokens(1100, 1000);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = static_cast<Token>(1000 + (i * 37) % 9000);
  for (const float threshold : {0.0F, 1.0F}) {
    executor.SetMoqThreshold(threshold);
    for (const std::size_t width : {1, 2, 3, 4, 5, 6, 8}) {
      executor.Reset();
      (void)executor.ForwardPromptBatch(std::span(tokens).first(512));
      std::uint32_t pos = 512;
      std::chrono::steady_clock::time_point begin;
      for (int i = 0; i < 24; ++i) {
        if (i == 8)
          begin = std::chrono::steady_clock::now();
        if (width == 1) {
          (void)executor.ForwardToken(tokens[pos], pos);
        } else {
          executor.SaveState(pos);
          (void)executor.ForwardVerificationChunk(
              std::span(tokens).subspan(pos, width), pos);
          executor.FinishVerification();
        }
        pos += static_cast<std::uint32_t>(width);
      }
      std::cout << name << " threshold " << threshold << " rows " << width
                << ": "
                << std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - begin)
                           .count() /
                       16.0
                << " ms\n";
    }
  }
}
}  // namespace

int main(int argc, const char* const* argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "timing" && (argc == 3 || argc == 4)) {
      auto executor = Make(argc == 4 ? LoadMoq(argv[2], argv[3], 0.0F)
                                     : LoadPlain(argv[2]));
      Timing(*executor, argc == 4 ? "moq" : "plain");
      return 0;
    }
    if (mode == "reference" && argc == 5) {
      Reference(argv[2], ReadDocs(argv[3]), argv[4]);
      return 0;
    }
    if ((mode != "planes" || argc != 7) &&
        (mode != "served" || argc < 7 || argc > 8) &&
        (mode != "blocks" || argc != 9)) {
      std::cerr << "usage: qwen27b_moq_quality reference Q8 DOCS LOGITS\n"
                   "       qwen27b_moq_quality planes Q4 Q8 DOCS LOGITS OUT\n"
                   "       qwen27b_moq_quality served Q4 Q8 DOCS LOGITS OUT "
                   "[THRESHOLD]\n"
                   "       qwen27b_moq_quality blocks Q4 Q8 DOCS LOGITS OUT "
                   "ROWS THRESHOLD\n"
                   "       qwen27b_moq_quality timing GGUF [Q8]\n";
      return 2;
    }
    const auto docs = ReadDocs(argv[4]);
    std::ofstream out(argv[6]);
    out.precision(9);
    if (mode == "planes")
      Planes(argv[2], argv[3], docs, argv[5], out);
    else if (mode == "blocks")
      Blocks(argv[2], argv[3], docs, argv[5], out, std::stoul(argv[7]),
             std::stof(argv[8]));
    else
      Served(argv[2], argv[3], docs, argv[5], out, argc == 8,
             argc == 8 ? std::stof(argv[7]) : 0.0F);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
