// Every ICU service Gufo calls, against the ICU it links. The Nix package
// links an ICU whose data holds only the items in .devops/nix/icu/keep.txt;
// a service whose data item is missing reports U_MISSING_RESOURCE_ERROR or
// U_FILE_ACCESS_ERROR here instead of failing a request.
//
// Callers: NFC and character properties in the tokenizers (src/families/qwen/
// text, src/models/*/tokenizer.cpp), UnicodeSet in JSON Schema patterns
// (src/runtime/constraint/json_schema_regex.cpp, which takes any property a
// schema names) and RegexPattern with a model's split regex
// (src/models/qwen_image_21/tokenizer.cpp).

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/uchar.h>
#include <unicode/uniset.h>
#include <unicode/unistr.h>
#include <unicode/utypes.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>

namespace {

int failures = 0;

void Check(bool ok, std::string_view what, UErrorCode status = U_ZERO_ERROR) {
  if (ok && U_SUCCESS(status))
    return;
  ++failures;
  std::fprintf(stderr, "FAIL %.*s (%s)\n", static_cast<int>(what.size()),
               what.data(), u_errorName(status));
}

icu::UnicodeString U(std::string_view utf8) {
  return icu::UnicodeString::fromUTF8(utf8);
}

std::string Utf8(const icu::UnicodeString& text) {
  std::string out;
  text.toUTF8String(out);
  return out;
}

void Normalizes(const icu::Normalizer2* (*get)(UErrorCode&),
                std::string_view name, std::string_view input,
                std::string_view expected) {
  UErrorCode status = U_ZERO_ERROR;
  const auto* normalizer = get(status);
  std::string out;
  if (U_SUCCESS(status))
    out = Utf8(normalizer->normalize(U(input), status));
  Check(out == expected, name, status);
}

void Properties() {
  Check(u_charType(U'é') == U_LOWERCASE_LETTER, "u_charType letter");
  Check((U_GET_GC_MASK(U'٣') & U_GC_N_MASK) != 0, "U_GET_GC_MASK digit");
  Check((U_GET_GC_MASK(0x0301) & U_GC_M_MASK) != 0, "U_GET_GC_MASK mark");
  Check(u_isUWhiteSpace(0x3000), "u_isUWhiteSpace");
  Check(u_hasBinaryProperty(0x2029, UCHAR_WHITE_SPACE), "UCHAR_WHITE_SPACE");
  Check(u_foldCase(U'Σ', U_FOLD_CASE_DEFAULT) == U'σ', "u_foldCase");
}

// A set pattern with its expected members and non-members.
void Set(std::string_view pattern, std::u32string_view in,
         std::u32string_view out = {}, std::string_view string = {}) {
  UErrorCode status = U_ZERO_ERROR;
  const icu::UnicodeSet set(U(pattern), 0, nullptr, status);
  bool ok = U_SUCCESS(status) && !set.isBogus();
  for (const char32_t c : in)
    ok = ok && set.contains(static_cast<UChar32>(c));
  for (const char32_t c : out)
    ok = ok && !set.contains(static_cast<UChar32>(c));
  if (!string.empty())
    ok = ok && set.contains(U(string));
  Check(ok, pattern, status);
}

void Sets() {
  Set("[\\p{L}\\p{N}]", U"aé日٣", U" -");
  Set("[[:Greek:]&[:Ll:]]", U"αω", U"ΑA");
  Set("\\p{Script_Extensions=Hira}", U"ぁー", U"a");
  Set("\\p{Block=Basic_Latin}", U"a~", U"é");
  // Character names (unames.icu).
  Set("[\\N{LATIN SMALL LETTER A}\\N{SNOWMAN}]", U"a☃", U"b");
  Set("\\p{Name=WHITE SMILING FACE}", U"☺", U"☃");
  // Emoji properties (uemoji.icu), including a property of strings.
  Set("\\p{Emoji_Presentation}", U"😀", U"a");
  Set("\\p{RGI_Emoji_Flag_Sequence}", U"", U"a", "🇮🇹");
  // Indic layout properties (ulayout.icu).
  Set("\\p{InPC=Top}", U"े", U"a");
  Set("\\p{InSC=Virama}", U"्", U"a");
  Set("\\p{vo=U}", U"日", U"a");
  // Normalization properties (nfkc*.nrm).
  Set("\\p{NFKC_QC=N}", U"ﬁ", U"a");
  Set("\\p{Changes_When_NFKC_Casefolded}", U"Aﬁ", U"a");
  Set("\\p{White_Space}", U" \t\u3000", U"a");
}

// Every match of pattern in input, joined with '|'.
std::string Matches(std::string_view pattern, std::string_view input,
                    uint32_t flags, UErrorCode& status) {
  const std::unique_ptr<icu::RegexPattern> compiled(
      icu::RegexPattern::compile(U(pattern), flags, status));
  if (U_FAILURE(status))
    return {};
  const auto text = U(input);
  const std::unique_ptr<icu::RegexMatcher> matcher(
      compiled->matcher(text, status));
  std::string out;
  while (U_SUCCESS(status) && matcher->find(status)) {
    if (!out.empty())
      out += '|';
    out += Utf8(matcher->group(status));
  }
  return out;
}

void Regex(std::string_view name, std::string_view pattern,
           std::string_view input, std::string_view expected,
           uint32_t flags = 0) {
  UErrorCode status = U_ZERO_ERROR;
  const auto got = Matches(pattern, input, flags, status);
  Check(got == expected, name, status);
  if (got != expected && U_SUCCESS(status))
    std::fprintf(stderr, "  got %s\n", got.c_str());
}

void Regexes() {
  // A Qwen split regex, as tokenizer GGUFs carry it.
  Regex("qwen split",
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
        "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
        "Hello, 世界 42", "Hello|,| 世界| |4|2");
  // Grapheme clusters (brkitr/char.brk).
  Regex("grapheme \\X", "\\X", "é🇮🇹", "é|🇮🇹");
  // Unicode word boundaries (brkitr/word.brk and its dictionaries).
  Regex("word boundary CJK", "\\w+?\\b", "日本語のテキスト",
        "日本語|の|テキスト", UREGEX_UWORD);
  Regex("word boundary Thai", "\\w+?\\b", "สวัสดีครับ", "สวัสดี|ครับ", UREGEX_UWORD);
  Regex("word boundary Lao", "\\w+?\\b", "ສະບາຍດີເພື່ອນ", "ສະບາຍດີ|ເພື່ອນ",
        UREGEX_UWORD);
  Regex("word boundary Khmer", "\\w+?\\b", "សួស្តីពិភពលោក", "សួស្តី|ពិភពលោក",
        UREGEX_UWORD);
  Regex("word boundary Burmese", "\\w+?\\b", "မင်္ဂလာပါခင်ဗျား", "မင်္ဂလာ|ပါ|ခင်ဗျား",
        UREGEX_UWORD);
  Regex("names \\N", "\\N{SNOWMAN}+", "a☃☃b", "☃☃");
  Regex("emoji \\p", "\\p{Emoji_Presentation}", "a😀b", "😀");
}

}  // namespace

int main() {
  Normalizes(icu::Normalizer2::getNFCInstance, "NFC", "é", "é");
  Normalizes(icu::Normalizer2::getNFDInstance, "NFD", "é", "é");
  Normalizes(icu::Normalizer2::getNFKCInstance, "NFKC", "ﬁ²", "fi2");
  Normalizes(icu::Normalizer2::getNFKCCasefoldInstance, "NFKC_Casefold", "ﬁA",
             "fia");
  Properties();
  Sets();
  Regexes();
  if (failures != 0) {
    std::fprintf(stderr, "%d ICU check(s) failed\n", failures);
    return 1;
  }
  std::puts("icu_data_test: all ICU services work");
  return 0;
}
