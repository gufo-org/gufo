// The small vocabulary a drafter scores (Model::SelectDraftVocabulary), chosen
// from the tokenizer alone: before the upload, which counts its tables.
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::models::qwen4exp {

bool Model::SelectDraftVocabulary(DraftVocabulary* vocabulary,
                                  std::string* error_msg) {
  const auto rows = static_cast<std::uint32_t>(weights_->output.rows);
  if ((mtp_weights_ || !options_.dflash_model_path.empty()) &&
      rows > draft_prefix_) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = draft_prefix_; id < rows; ++id)
      if (tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    if (specials.size() < speculative::kDraftVocabExtraRows && !mtp_weights_) {
      // DFlash2 (Dflash2::Target::prefix): the drafter keeps the tables.
      draft_specials_ = static_cast<std::uint32_t>(specials.size());
      d2_specials_ = std::move(specials);
      d2_subset_ = true;
    } else if (specials.size() < speculative::kDraftVocabExtraRows) {
      // MTP: a request's table also takes each draft vocabulary extension
      // group (ModelTraits::DraftExtension) once the request commits one of
      // the group's triggers.
      auto extension =
          options_.traits->DraftExtension(*tokenizer_, draft_prefix_, rows);
      if (extension.groups.size() > speculative::kDraftExtensionGroups) {
        if (error_msg != nullptr)
          *error_msg = "too many draft extension groups";
        return false;
      }
      const auto vocab = static_cast<std::size_t>(rows);
      draft_extension_group_.assign(vocab, 0);
      draft_extension_widens_.assign(vocab, 0);
      std::vector<std::vector<std::int32_t>> groups;
      for (std::size_t g = 0; g < extension.groups.size(); ++g) {
        const auto bit = static_cast<std::uint16_t>(1U << g);
        auto& group = extension.groups[g];
        for (const auto id : group.triggers)
          if (id >= 0 && static_cast<std::size_t>(id) < vocab)
            draft_extension_widens_[static_cast<std::size_t>(id)] |= bit;
        for (const auto id : group.ids) {
          if (id < 0 || static_cast<std::size_t>(id) >= vocab ||
              draft_extension_group_[static_cast<std::size_t>(id)] != 0) {
            if (error_msg != nullptr)
              *error_msg = "draft extension groups must be disjoint";
            return false;
          }
          draft_extension_group_[static_cast<std::size_t>(id)] = bit;
        }
        groups.push_back(std::move(group.ids));
      }
      draft_specials_ = static_cast<std::uint32_t>(specials.size());
      draft_subset_ = true;
      *vocabulary = {.used = true,
                     .specials = std::move(specials),
                     .groups = std::move(groups)};
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4exp
