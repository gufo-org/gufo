#include "src/models/clef_2/request.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace gufo::models::clef_2 {
namespace {

constexpr std::string_view kHead =
    "<|im_start|>system\n"
    "Read the complete state and schema. Decide every field jointly. Each "
    "answer must be exactly one of that field's allowed options."
    "<|im_end|>\n<|im_start|>user\nSTATE:\n";
constexpr std::string_view kTail =
    "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    "JOINT SCHEMA DECISIONS:";

/// Python's bool(value) of a parsed JSON value; absent counts as None.
bool Truthy(const json::Value* value) {
  if (value == nullptr)
    return false;
  switch (value->type()) {
    case json::Value::Type::kNull:
      return false;
    case json::Value::Type::kBool:
      return value->as_bool();
    case json::Value::Type::kNumber:
      return value->as_double() != 0;
    case json::Value::Type::kString:
      return !value->str().empty();
    default:
      return !value->empty();
  }
}

/// repr() of a Python float.
void AppendFloat(double value, std::string* out) {
  if (!std::isfinite(value)) {
    *out += value < 0 ? "-Infinity" : "Infinity";
    return;
  }
  std::array<char, 40> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                    std::chars_format::scientific);
  if (error != std::errc{})
    throw std::runtime_error("number formatting failed");
  std::string_view text(buffer.data(),
                        static_cast<std::size_t>(end - buffer.data()));
  if (text.starts_with('-')) {
    *out += '-';
    text.remove_prefix(1);
  }
  const auto mark = text.find('e');
  const int exponent = std::atoi(std::string(text.substr(mark + 1)).c_str());
  std::string digits(text.substr(0, 1));
  if (mark > 2)
    digits += text.substr(2, mark - 2);
  const int count = static_cast<int>(digits.size());
  if (exponent < -4 || exponent >= 16) {
    *out += digits[0];
    if (count > 1)
      *out += "." + digits.substr(1);
    std::array<char, 8> tail{};
    (void)std::snprintf(tail.data(), tail.size(), "e%c%02d",
                        exponent < 0 ? '-' : '+', std::abs(exponent));
    *out += tail.data();
  } else if (exponent < 0) {
    *out += "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') +
            digits;
  } else if (count <= exponent + 1) {
    *out += digits +
            std::string(static_cast<std::size_t>(exponent + 1 - count), '0') +
            ".0";
  } else {
    const auto point = static_cast<std::size_t>(exponent + 1);
    *out += digits.substr(0, point) + "." + digits.substr(point);
  }
}

void AppendNumber(const json::Value& value, std::string* out) {
  // Python reads a token without fraction and exponent as an integer of any
  // size, and every other one as a double.
  const auto token = value.dump(json::Value::Numbers::kAsParsed);
  if (token.find_first_of(".eE") != std::string::npos)
    AppendFloat(value.as_double(), out);
  else
    *out += token == "-0" ? "0" : token;
}

// NOLINTNEXTLINE(misc-no-recursion)
void AppendJson(const json::Value& value, std::string* out) {
  switch (value.type()) {
    case json::Value::Type::kNumber:
      AppendNumber(value, out);
      break;
    case json::Value::Type::kArray: {
      *out += '[';
      bool first = true;
      for (const auto& item : value.items()) {
        if (!std::exchange(first, false))
          *out += ',';
        AppendJson(item, out);
      }
      *out += ']';
      break;
    }
    case json::Value::Type::kObject: {
      // UTF-8 bytes sort as the code points Python compares.
      std::vector<const json::Value::Member*> members;
      for (const auto& member : value.members())
        members.push_back(&member);
      std::ranges::stable_sort(members, {}, &json::Value::Member::first);
      *out += '{';
      bool first = true;
      for (const auto* member : members) {
        if (!std::exchange(first, false))
          *out += ',';
        *out += json::Value(member->first).dump() + ":";
        AppendJson(member->second, out);
      }
      *out += '}';
      break;
    }
    default:
      *out += value.dump();
  }
}

QuestionType TypeOf(const json::Value& question) {
  const auto type = question.member_str("type");
  if (type == "noul")
    return QuestionType::kNoul;
  return type == "choice" ? QuestionType::kChoice : QuestionType::kScore;
}

/// The levels of a score question. Python enumerates the keys of an object.
std::vector<json::Value> Levels(const json::Value& criteria) {
  if (criteria.is_array())
    return criteria.items();
  std::vector<json::Value> levels;
  for (const auto& member : criteria.members())
    levels.emplace_back(member.first);
  return levels;
}

using Option = std::pair<std::string, json::Value>;

std::vector<Option> Options(const json::Value& question) {
  const auto* criteria = question.find("criteria");
  std::vector<Option> options;
  switch (TypeOf(question)) {
    case QuestionType::kNoul:
      options = {{"true", "The proposition is true or the answer is yes."},
                 {"false", "The proposition is false or the answer is no."}};
      for (auto& [id, description] : options) {
        if (const auto* own = criteria ? criteria->find(id) : nullptr)
          description = *own;
      }
      break;
    case QuestionType::kChoice:
      options = criteria->members();
      std::ranges::stable_sort(options, {}, &Option::first);
      break;
    case QuestionType::kScore:
      for (auto& level : Levels(*criteria))
        options.emplace_back(std::to_string(options.size()), std::move(level));
      break;
  }
  return options;
}

/// Python's round(value, 4).
double Round4(double value) {
  std::array<char, 64> buffer{};
  (void)std::snprintf(buffer.data(), buffer.size(), "%.4f", value);
  return std::strtod(buffer.data(), nullptr);
}

/// In F32, as the reference computes them.
std::vector<double> Softmax(const std::vector<float>& logits) {
  const float top = std::ranges::max(logits);
  std::vector<float> weights;
  float sum = 0;
  for (const float logit : logits) {
    if (!std::isfinite(logit))
      throw std::runtime_error("the decision head gave no finite result");
    sum += weights.emplace_back(std::exp(logit - top));
  }
  std::vector<double> probabilities;
  for (const float weight : weights)
    probabilities.push_back(weight / sum);
  return probabilities;
}

json::Value AnswerOne(const json::Value& question, const Question& encoded,
                      const std::vector<double>& probabilities) {
  auto answer = json::Value::object();
  answer.append_member("type", question.member_str("type"));
  if (encoded.type == QuestionType::kNoul) {
    answer.append_member("noul", Round4(probabilities[0]));
    return answer;
  }
  auto listed = json::Value::object();
  if (encoded.type == QuestionType::kChoice) {
    // In the request's order; the first of equal options wins.
    const std::string* choice = nullptr;
    double confidence = 0;
    for (const auto& member : question.find("criteria")->members()) {
      const auto at = std::ranges::find(encoded.option_ids, member.first) -
                      encoded.option_ids.begin();
      const double p = probabilities[static_cast<std::size_t>(at)];
      if (choice == nullptr || p > confidence) {
        choice = &member.first;
        confidence = p;
      }
      listed.append_member(member.first, Round4(p));
    }
    answer.append_member("choice", *choice);
    answer.append_member("confidence", Round4(confidence));
  } else {
    const auto levels = Levels(*question.find("criteria"));
    auto legend = json::Value::object();
    double score = 0;
    for (std::size_t i = 0; i < levels.size(); ++i) {
      score += static_cast<double>(i) * probabilities[i];
      legend.append_member(encoded.option_ids[i], levels[i]);
      listed.append_member(encoded.option_ids[i], Round4(probabilities[i]));
    }
    answer.append_member("score", Round4(score));
    answer.append_member("confidence", Round4(std::ranges::max(probabilities)));
    answer.append_member("legend", std::move(legend));
  }
  answer.append_member("probabilities", std::move(listed));
  return answer;
}

}  // namespace

std::string Render(const json::Value& value) {
  if (value.is_string())
    return value.str();
  std::string out;
  AppendJson(value, &out);
  return out;
}

void Validate(const json::Value& request) {
  const auto* model = request.find("model");
  // `gufo decide` and the API accept a request without a model name.
  if ((model != nullptr && !model->is_string()) || !request.contains("state"))
    throw std::invalid_argument("model and state are required");
  const auto* questions = request.find("questions");
  if (questions == nullptr || !questions->is_object() || questions->empty())
    throw std::invalid_argument("at least one question is required");
  for (const auto& [id, question] : questions->members()) {
    const auto type = question.member_str("type");
    if (type != "noul" && type != "choice" && type != "score")
      throw std::invalid_argument(id + ": type must be noul, choice, or score");
    const auto* criteria = question.find("criteria");
    const bool given = Truthy(criteria);
    if (type != "noul" && !given)
      throw std::invalid_argument(id + ": criteria must not be empty");
    if (!given || criteria->is_object())
      continue;
    if (type != "score")
      throw std::invalid_argument(id + ": criteria must be an object");
    if (!criteria->is_array())
      throw std::invalid_argument(id + ": criteria must be an array");
  }
}

std::string_view PromptHead() noexcept {
  return kHead;
}

EncodedRequest Encode(const json::Value& request, const Tokenize& tokenize,
                      std::span<const std::uint32_t> media,
                      std::size_t max_tokens) {
  EncodedRequest out;
  // Every piece is tokenized on its own, so that no token crosses a span.
  Tokens schema;
  const auto append = [&](std::string_view text) {
    const auto tokens = tokenize(text);
    TokenSpan span{static_cast<std::uint32_t>(schema.size()), 0};
    schema.insert(schema.end(), tokens.begin(), tokens.end());
    span.end = static_cast<std::uint32_t>(schema.size());
    return span;
  };
  append("\n\nSCHEMA FIELDS:\n");
  for (const auto& [id, question] : request.find("questions")->members()) {
    auto& encoded = out.questions.emplace_back();
    encoded.id = id;
    encoded.type = TypeOf(question);
    append("\nFIELD " + std::to_string(out.questions.size()) + "\nID: " + id +
           "\nTYPE: " + question.member_str("type") + "\nINSTRUCTION: ");
    const auto* instructions = question.find("instructions");
    const bool named =
        instructions != nullptr && !instructions->is_null() &&
        !(instructions->is_string() && instructions->str().empty());
    encoded.instructions = append(named ? Render(*instructions) : id);
    // The reference averages the hidden states of these tokens.
    if (encoded.instructions.begin == encoded.instructions.end)
      throw std::invalid_argument(
          "a question without an id needs instructions");
    append("\nALLOWED OPTIONS:\n");
    for (auto& [option, description] : Options(question)) {
      append("OPTION " + std::to_string(encoded.options.size() + 1) + ": ");
      auto semantics = json::Value::object();
      semantics.append_member("option_id", option);
      if (!description.is_null())
        semantics.append_member("description", std::move(description));
      encoded.options.push_back(append(Render(semantics)));
      encoded.option_ids.push_back(std::move(option));
      append("\n");
    }
    append("END FIELD\n");
  }
  out.tokens = tokenize(kHead);
  out.tokens.insert(out.tokens.end(), media.begin(), media.end());
  const auto tail = tokenize(kTail);
  const auto fixed = out.tokens.size() + schema.size() + tail.size();
  if (fixed > max_tokens) {
    throw std::invalid_argument("schema requires " + std::to_string(fixed) +
                                " tokens before state; maximum is " +
                                std::to_string(max_tokens));
  }
  const auto state = tokenize(Render(*request.find("state")));
  const auto kept = std::min(state.size(), max_tokens - fixed);
  out.tokens.insert(out.tokens.end(), state.begin(),
                    state.begin() + static_cast<std::ptrdiff_t>(kept));
  const auto offset = static_cast<std::uint32_t>(out.tokens.size());
  const auto shift = [offset](TokenSpan& span) {
    span.begin += offset;
    span.end += offset;
  };
  for (auto& question : out.questions) {
    shift(question.instructions);
    std::ranges::for_each(question.options, shift);
  }
  out.tokens.insert(out.tokens.end(), schema.begin(), schema.end());
  out.tokens.insert(out.tokens.end(), tail.begin(), tail.end());
  return out;
}

json::Value Answer(const json::Value& request, const EncodedRequest& encoded,
                   std::span<const std::vector<float>> logits) {
  const auto* questions = request.find("questions");
  auto answers = json::Value::object();
  for (std::size_t i = 0; i < encoded.questions.size(); ++i) {
    answers.append_member(encoded.questions[i].id,
                          AnswerOne(questions->members()[i].second,
                                    encoded.questions[i], Softmax(logits[i])));
  }
  auto usage = json::Value::object();
  usage.append_member("input_tokens", encoded.tokens.size());
  usage.append_member("output_tokens", 0);
  auto response = json::Value::object();
  response.append_member("model", request.member_str("model"));
  response.append_member("answers", std::move(answers));
  response.append_member("usage", std::move(usage));
  return response;
}

}  // namespace gufo::models::clef_2
