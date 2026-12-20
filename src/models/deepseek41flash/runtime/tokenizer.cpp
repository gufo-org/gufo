#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <unicode/uchar.h>

#include "native_internal.h"

using token_vec = ds41_tokens;

[[noreturn]] static void tokenizer_die(const char* message) {
  throw std::runtime_error(message);
}

static void *tokenizer_malloc(size_t size) {
    void *pointer = malloc(size);
    if (!pointer && size != 0) tokenizer_die("out of memory");
    return pointer;
}

static void *tokenizer_calloc(size_t count, size_t size) {
    if (size != 0 && count > SIZE_MAX / size) {
        tokenizer_die("allocation size overflow");
    }
    void *pointer = calloc(count, size);
    if (!pointer && count != 0 && size != 0) tokenizer_die("out of memory");
    return pointer;
}

static void *tokenizer_realloc(void *pointer, size_t size) {
    void *result = realloc(pointer, size);
    if (!result && size != 0) tokenizer_die("out of memory");
    return result;
}

static uint64_t hash_bytes(const char *pointer, uint64_t length) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (uint64_t i = 0; i < length; ++i) {
        hash ^= (uint8_t)pointer[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static bool string_view_equal(ds41_string_view left, ds41_string_view right) {
    return left.len == right.len &&
           memcmp(left.ptr, right.ptr, (size_t)left.len) == 0;
}

/* =========================================================================
 * Tokenizer and Chat Prompt Encoding.
 * =========================================================================
 *
 * DeepSeek V4 Flash stores a GPT-2 style byte-level BPE tokenizer in GGUF.
 * The implementation below is intentionally small.  It loads token strings
 * and merge ranks from the mmaped file, builds two open-addressed hash tables,
 * and applies BPE to user text.  Chat special tokens are inserted directly by
 * ID; user text goes through BPE.
 */

struct str_i32_entry {
    ds41_string_view key;
    int value;
    bool used;
};

struct str_i32_table {
    str_i32_entry *entry;
    uint64_t cap;
    uint64_t used;
};

static uint64_t next_pow2(uint64_t n) {
    uint64_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

static void table_init(str_i32_table *t, uint64_t expected) {
    t->cap = next_pow2(expected * 2 + 16);
    t->used = 0;
    t->entry = static_cast<str_i32_entry *>(
        tokenizer_calloc(static_cast<size_t>(t->cap), sizeof(t->entry[0])));
}

static void table_free(str_i32_table *t) {
    free(t->entry);
    memset(t, 0, sizeof(*t));
}

static void table_put(str_i32_table *t, ds41_string_view key, int value) {
    uint64_t mask = t->cap - 1;
    uint64_t i = hash_bytes(key.ptr, key.len) & mask;

    while (t->entry[i].used) {
        if (string_view_equal(t->entry[i].key, key)) {
            t->entry[i].value = value;
            return;
        }
        i = (i + 1) & mask;
    }

    t->entry[i].used = true;
    t->entry[i].key = key;
    t->entry[i].value = value;
    t->used++;
}

static bool table_get(const str_i32_table *t, const char *ptr, uint64_t len, int *value) {
    if (t->cap == 0) return false;

    uint64_t mask = t->cap - 1;
    uint64_t i = hash_bytes(ptr, len) & mask;

    while (t->entry[i].used) {
        ds41_string_view key = t->entry[i].key;
        if (key.len == len && memcmp(key.ptr, ptr, len) == 0) {
            *value = t->entry[i].value;
            return true;
        }
        i = (i + 1) & mask;
    }
    return false;
}

static void token_vec_push(token_vec *tv, int token) {
    if (tv->len == tv->cap) {
        tv->cap = tv->cap ? tv->cap * 2 : 64;
        tv->v = static_cast<int *>(
            tokenizer_realloc(tv->v,
                              static_cast<size_t>(tv->cap) * sizeof(tv->v[0])));
    }
    tv->v[tv->len++] = token;
}

static void token_vec_free(token_vec *tv) {
    free(tv->v);
    memset(tv, 0, sizeof(*tv));
}

void ds41_tokens_push(ds41_tokens *tv, int token) {
    token_vec_push(tv, token);
}

void ds41_tokens_free(ds41_tokens *tv) {
    token_vec_free(tv);
}

void ds41_tokens_copy(ds41_tokens *dst, const ds41_tokens *src) {
    dst->len = 0;
    for (int i = 0; i < src->len; i++) token_vec_push(dst, src->v[i]);
}

bool ds41_tokens_starts_with(const ds41_tokens *tokens, const ds41_tokens *prefix) {
    if (prefix->len > tokens->len) return false;
    for (int i = 0; i < prefix->len; i++) {
        if (tokens->v[i] != prefix->v[i]) return false;
    }
    return true;
}

struct ds41_vocab {
    ds41_string_view *token;
    int n_vocab;
    int bos_id;
    int eos_id;
    int system_id;
    int user_id;
    int assistant_id;
    int think_start_id;
    int think_end_id;
    int dsml_id;
    int image_id;
    int grounding_id[8];
    str_i32_table token_to_id;
    str_i32_table merge_rank;
};

static void utf8_put(char **p, uint32_t cp) {
    if (cp <= 0x7f) {
        *(*p)++ = (char)cp;
    } else if (cp <= 0x7ff) {
        *(*p)++ = (char)(0xc0 | (cp >> 6));
        *(*p)++ = (char)(0x80 | (cp & 0x3f));
    } else if (cp <= 0xffff) {
        *(*p)++ = (char)(0xe0 | (cp >> 12));
        *(*p)++ = (char)(0x80 | ((cp >> 6) & 0x3f));
        *(*p)++ = (char)(0x80 | (cp & 0x3f));
    } else {
        *(*p)++ = (char)(0xf0 | (cp >> 18));
        *(*p)++ = (char)(0x80 | ((cp >> 12) & 0x3f));
        *(*p)++ = (char)(0x80 | ((cp >> 6) & 0x3f));
        *(*p)++ = (char)(0x80 | (cp & 0x3f));
    }
}

static uint32_t gpt2_byte_to_codepoint(uint8_t b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174)) {
        return b;
    }

    uint32_t n = 0;
    for (uint32_t x = 0; x < 256; x++) {
        if ((x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174)) {
            continue;
        }
        if (x == b) return 256 + n;
        n++;
    }
    return b;
}

/* GPT-2 byte-level BPE first maps raw bytes to printable Unicode codepoints
 * so merges can operate on UTF-8 strings without losing byte identity. */
static char *byte_encode(ds41_string_view in, uint64_t *out_len) {
    auto *out = static_cast<char *>(
        tokenizer_malloc(static_cast<size_t>(in.len) * 4 + 1));
    char *p = out;

    for (uint64_t i = 0; i < in.len; i++) {
        utf8_put(&p, gpt2_byte_to_codepoint((uint8_t)in.ptr[i]));
    }
    *p = '\0';
    *out_len = (uint64_t)(p - out);
    return out;
}

static int utf8_len_from_first_byte(uint8_t c) {
    if (c < 0x80) return 1;
    if ((c & 0xe0) == 0xc0) return 2;
    if ((c & 0xf0) == 0xe0) return 3;
    if ((c & 0xf8) == 0xf0) return 4;
    return 1;
}

struct owned_str {
    char *ptr;
    uint64_t len;
};

static owned_str owned_copy(const char *ptr, uint64_t len) {
    owned_str s;
    s.ptr = static_cast<char *>(tokenizer_malloc(static_cast<size_t>(len)));
    memcpy(s.ptr, ptr, (size_t)len);
    s.len = len;
    return s;
}

/* Look up the merge rank for two adjacent BPE symbols. */
static int bpe_rank(const ds41_vocab *vocab, const owned_str *a, const owned_str *b) {
    uint64_t len = a->len + 1 + b->len;
    char stack[512];
    char *buf = len <= sizeof(stack)
                    ? stack
                    : static_cast<char *>(
                          tokenizer_malloc(static_cast<size_t>(len)));

    memcpy(buf, a->ptr, (size_t)a->len);
    buf[a->len] = ' ';
    memcpy(buf + a->len + 1, b->ptr, (size_t)b->len);

    int rank = -1;
    table_get(&vocab->merge_rank, buf, len, &rank);

    if (buf != stack) free(buf);
    return rank;
}

/* Apply byte-level BPE to one regex-like pre-tokenized piece and emit token ids. */
static void bpe_emit_piece(const ds41_vocab *vocab,
                           ds41_string_view raw_piece,
                           token_vec *out) {
    uint64_t encoded_len = 0;
    char *encoded = byte_encode(raw_piece, &encoded_len);

    int n_sym = 0;
    int cap_sym = 32;
    auto *sym = static_cast<owned_str *>(
        tokenizer_calloc(static_cast<size_t>(cap_sym), sizeof(owned_str)));

    for (uint64_t off = 0; off < encoded_len;) {
        int n = utf8_len_from_first_byte((uint8_t)encoded[off]);
        if (off + (uint64_t)n > encoded_len) n = 1;
        if (n_sym == cap_sym) {
            cap_sym *= 2;
            sym = static_cast<owned_str *>(
                tokenizer_realloc(sym,
                                  static_cast<size_t>(cap_sym) *
                                      sizeof(sym[0])));
        }
        sym[n_sym++] = owned_copy(encoded + off, (uint64_t)n);
        off += (uint64_t)n;
    }

    for (;;) {
        int best_i = -1;
        int best_rank = INT32_MAX;

        for (int i = 0; i + 1 < n_sym; i++) {
            int rank = bpe_rank(vocab, &sym[i], &sym[i + 1]);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_i = i;
            }
        }

        if (best_i < 0) break;

        owned_str merged;
        merged.len = sym[best_i].len + sym[best_i + 1].len;
        merged.ptr = static_cast<char *>(
            tokenizer_malloc(static_cast<size_t>(merged.len)));
        memcpy(merged.ptr, sym[best_i].ptr, (size_t)sym[best_i].len);
        memcpy(merged.ptr + sym[best_i].len, sym[best_i + 1].ptr, (size_t)sym[best_i + 1].len);

        free(sym[best_i].ptr);
        free(sym[best_i + 1].ptr);
        sym[best_i] = merged;

        for (int j = best_i + 1; j + 1 < n_sym; j++) {
            sym[j] = sym[j + 1];
        }
        n_sym--;
    }

    for (int i = 0; i < n_sym; i++) {
        int token = -1;
        if (table_get(&vocab->token_to_id, sym[i].ptr, sym[i].len, &token)) {
            token_vec_push(out, token);
        } else {
            for (uint64_t j = 0; j < sym[i].len; j++) {
                if (table_get(&vocab->token_to_id, sym[i].ptr + j, 1, &token)) {
                    token_vec_push(out, token);
                }
            }
        }
        free(sym[i].ptr);
    }

    free(sym);
    free(encoded);
}

/*
 * DeepSeek's pre-tokenizer (tokenizer.json): a Sequence of three Split
 * pre-tokenizers with "Isolated" behavior, each applied to every piece the
 * previous one produced, then ByteLevel without its own regex:
 *
 *   1. \p{N}{1,3}
 *   2. [一-龥぀-ゟ゠-ヿ]+
 *   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
 *      | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
 *      |  ?[\p{P}\p{S}]+[\r\n]*
 *      | \s*[\r\n]+
 *      | \s+(?!\S)
 *      | \s+
 *
 * A Split keeps the text between matches as pieces too. The alternatives are
 * tried in order (Oniguruma takes the first that matches), \s is the
 * White_Space property, and the classes are Unicode general categories. The
 * split shape matters: different pieces lead to different BPE merges even
 * when the final text bytes are identical, e.g. " 🦉\n\n" (a symbol run keeps
 * its newlines) or ">;\n" in code.
 */
enum : uint8_t {
    kCharLetter = 1 << 0,
    kCharMark = 1 << 1,
    kCharNumber = 1 << 2,
    kCharPunctSymbol = 1 << 3,
    kCharSpace = 1 << 4,
    kCharNewline = 1 << 5, /* \r or \n */
    kCharCjk = 1 << 6,     /* the second split's ranges */
    kCharAsciiPunct = 1 << 7,
};

struct text_char {
    uint32_t offset; /* byte offset into the text */
    uint8_t cls;
    bool ascii_letter;
    bool ascii_space; /* U+0020, the optional prefix of a punctuation run */
};

/* One UTF-8 character at `pos`, or one byte of no class when the bytes are
 * not valid UTF-8 (request text is; a rendered prompt keeps that). */
static uint32_t decode_char(const char *s, uint64_t len, uint64_t pos, UChar32 *cp) {
    const uint8_t c = (uint8_t)s[pos];
    const int n = utf8_len_from_first_byte(c);
    *cp = -1;
    if (n == 1) {
        if (c < 0x80) *cp = c;
        return 1;
    }
    if (pos + (uint64_t)n > len) return 1;
    UChar32 value = c & (0x7f >> n);
    for (int i = 1; i < n; i++) {
        const uint8_t b = (uint8_t)s[pos + i];
        if ((b & 0xc0) != 0x80) return 1;
        value = (value << 6) | (b & 0x3f);
    }
    static const UChar32 kMin[] = {0, 0, 0x80, 0x800, 0x10000};
    if (value < kMin[n] || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff))
        return 1;
    *cp = value;
    return (uint32_t)n;
}

static uint8_t char_class(UChar32 cp) {
    if (cp < 0) return 0;
    if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return kCharLetter;
        if (cp >= '0' && cp <= '9') return kCharNumber;
        if (cp == '\r' || cp == '\n') return kCharSpace | kCharNewline;
        if (cp == ' ' || (cp >= '\t' && cp <= '\f')) return kCharSpace;
        if (cp > ' ' && cp < 0x7f) return kCharPunctSymbol | kCharAsciiPunct;
        return 0;
    }
    const uint32_t gc = U_GET_GC_MASK(cp);
    uint8_t cls = 0;
    if (gc & U_GC_L_MASK) cls |= kCharLetter;
    if (gc & U_GC_M_MASK) cls |= kCharMark;
    if (gc & U_GC_N_MASK) cls |= kCharNumber;
    if (gc & (U_GC_P_MASK | U_GC_S_MASK)) cls |= kCharPunctSymbol;
    if (u_isUWhiteSpace(cp)) cls |= kCharSpace;
    if ((cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x30ff))
        cls |= kCharCjk;
    return cls;
}

/* The text's characters, then an end marker at offset `len`. */
static std::vector<text_char> decode_text(const char *text, uint64_t len) {
    if (len > UINT32_MAX) tokenizer_die("request text is too long to tokenize");
    std::vector<text_char> chars;
    chars.reserve((size_t)len + 1);
    for (uint64_t pos = 0; pos < len;) {
        UChar32 cp;
        const uint32_t n = decode_char(text, len, pos, &cp);
        chars.push_back({(uint32_t)pos, char_class(cp),
                         (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z'),
                         cp == ' '});
        pos += n;
    }
    chars.push_back({(uint32_t)len, 0, false, false});
    return chars;
}

/* The end of the third split's match at chars[i] within [i, end), or i
 * without one. */
static size_t main_match_end(const std::vector<text_char> &c, size_t i, size_t end) {
    const auto has = [&](size_t k, uint8_t cls) { return k < end && (c[k].cls & cls); };
    const auto run = [&](size_t k, uint8_t cls) {
        while (has(k, cls)) k++;
        return k;
    };
    /* [ASCII punctuation][A-Za-z]+ */
    if (has(i, kCharAsciiPunct) && i + 1 < end && c[i + 1].ascii_letter) {
        size_t k = i + 1;
        while (k < end && c[k].ascii_letter) k++;
        return k;
    }
    /* [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ */
    if (!has(i, kCharNewline | kCharLetter | kCharPunctSymbol) &&
        has(i + 1, kCharLetter | kCharMark))
        return run(i + 1, kCharLetter | kCharMark);
    if (has(i, kCharLetter | kCharMark)) return run(i, kCharLetter | kCharMark);
    /*  ?[\p{P}\p{S}]+[\r\n]* */
    const size_t symbols = c[i].ascii_space && has(i + 1, kCharPunctSymbol) ? i + 1 : i;
    if (has(symbols, kCharPunctSymbol))
        return run(run(symbols, kCharPunctSymbol), kCharNewline);
    if (!has(i, kCharSpace)) return i;
    const size_t spaces = run(i, kCharSpace);
    /* \s*[\r\n]+ ends after the run's last newline. */
    for (size_t k = spaces; k > i; k--)
        if (c[k - 1].cls & kCharNewline) return k;
    /* \s+(?!\S), then \s+ */
    if (spaces == end || spaces - i == 1) return spaces;
    return spaces - 1;
}

/* Emits the pieces of chars [begin, end) for split `stage` (0-2) and the
 * splits after it, as byte ranges. */
template <typename Emit>
static void split_pieces(const std::vector<text_char> &c, size_t begin, size_t end,
                         int stage, Emit &emit) {
    const auto piece = [&](size_t from, size_t to) {
        if (from == to) return;
        if (stage == 2)
            emit((uint64_t)c[from].offset, (uint64_t)c[to].offset);
        else
            split_pieces(c, from, to, stage + 1, emit);
    };
    size_t gap = begin;
    for (size_t i = begin; i < end;) {
        size_t next = i;
        if (stage == 0) {
            while (next < end && next - i < 3 && (c[next].cls & kCharNumber)) next++;
        } else if (stage == 1) {
            while (next < end && (c[next].cls & kCharCjk)) next++;
        } else {
            next = main_match_end(c, i, end);
        }
        if (next == i) {
            i++;
            continue;
        }
        piece(gap, i);
        piece(i, next);
        i = gap = next;
    }
    piece(gap, end);
}

/* Calls emit(begin, end) with each piece's byte range, in order. */
template <typename Emit>
static void pre_tokenize(const char *text, uint64_t len, Emit &&emit) {
    if (len == 0) return;
    const std::vector<text_char> chars = decode_text(text, len);
    split_pieces(chars, 0, chars.size() - 1, 0, emit);
}

/* `text` is `len` bytes, NUL included: request text may carry U+0000. */
static void bpe_tokenize_text(const ds41_vocab *vocab, const char *text,
                              uint64_t len, token_vec *out) {
    // Borrow keys only for this immutable text span. Token IDs depend on the
    // vocabulary, so the memo never outlives the call or crosses model reloads.
    std::unordered_map<std::string_view, std::vector<int>> pieces;
    constexpr size_t kMemoPieces = 512;
    if (len >= 1024) pieces.reserve(kMemoPieces);

    pre_tokenize(text, len, [&](uint64_t start, uint64_t end) {
        const std::string_view piece(text + start, end - start);
        const bool memoize = len >= 1024 && piece.size() > 1 && piece.size() <= 64;
        if (memoize) {
            const auto found = pieces.find(piece);
            if (found != pieces.end()) {
                for (int token : found->second) token_vec_push(out, token);
                return;
            }
        }
        const int first = out->len;
        bpe_emit_piece(vocab, ds41_string_view{piece.data(), piece.size()}, out);
        if (memoize && pieces.size() < kMemoPieces && out->len > first)
            pieces.emplace(piece, std::vector<int>(out->v + first, out->v + out->len));
    });
}

static int vocab_lookup(const ds41_vocab *vocab, const char *text) {
    int token = -1;
    if (!table_get(&vocab->token_to_id, text, strlen(text), &token)) {
        fprintf(stderr, "ds41: required tokenizer token is missing: %s\n", text);
        tokenizer_die("required tokenizer token is missing");
    }
    return token;
}

static const char *const kGroundingMarkers[8] = {
    "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
    "<｜/box｜>",     "<｜box｜>",     "<｜/ref｜>",   "<｜ref｜>"};

/* Load token strings, special token ids, and merge ranks from GGUF metadata. */
ds41_vocab *ds41_vocab_create(const ds41_model *model) {
    ds41_string_iterator tokens;
    ds41_string_iterator merges;
    if (!ds41_model_string_array_begin(
            model, "tokenizer.ggml.tokens", &tokens) ||
        tokens.remaining > INT32_MAX) {
        tokenizer_die("GGUF tokenizer token table is missing or invalid");
    }
    if (!ds41_model_string_array_begin(
            model, "tokenizer.ggml.merges", &merges)) {
        tokenizer_die("GGUF tokenizer merge table is missing or invalid");
    }

    std::unique_ptr<ds41_vocab, decltype(&ds41_vocab_destroy)> owned(
        static_cast<ds41_vocab*>(tokenizer_calloc(1, sizeof(ds41_vocab))),
        ds41_vocab_destroy);
    auto* vocab = owned.get();
    vocab->n_vocab = (int)tokens.remaining;
    vocab->token = static_cast<ds41_string_view *>(
        tokenizer_calloc(static_cast<size_t>(vocab->n_vocab),
                         sizeof(vocab->token[0])));
    table_init(&vocab->token_to_id, tokens.remaining);

    for (int i = 0; i < vocab->n_vocab; i++) {
        if (!ds41_model_string_array_next(&tokens, &vocab->token[i])) {
            tokenizer_die("GGUF tokenizer token table ended early");
        }
        table_put(&vocab->token_to_id, vocab->token[i], i);
    }

    table_init(&vocab->merge_rank, merges.remaining);
    int rank = 0;
    ds41_string_view merge;
    while (ds41_model_string_array_next(&merges, &merge)) {
        table_put(&vocab->merge_rank, merge, rank++);
    }

    vocab->bos_id       = vocab_lookup(vocab, "<｜begin▁of▁sentence｜>");
    vocab->eos_id       = vocab_lookup(vocab, "<｜end▁of▁sentence｜>");
    vocab->system_id    = vocab_lookup(vocab, "<｜System｜>");
    vocab->user_id      = vocab_lookup(vocab, "<｜User｜>");
    vocab->assistant_id = vocab_lookup(vocab, "<｜Assistant｜>");
    vocab->think_start_id = vocab_lookup(vocab, "<think>");
    vocab->think_end_id = vocab_lookup(vocab, "</think>");
    vocab->dsml_id = vocab_lookup(vocab, "｜DSML｜");
    vocab->image_id = vocab_lookup(vocab, "<｜deepseek_image｜>");
    for (size_t i = 0; i < 8; i++) {
        int token = -1;
        if (!table_get(&vocab->token_to_id, kGroundingMarkers[i],
                       strlen(kGroundingMarkers[i]), &token))
            token = -1;
        vocab->grounding_id[i] = token;
    }
    return owned.release();
}

void ds41_vocab_destroy(ds41_vocab *vocab) {
    if (!vocab) return;
    free(vocab->token);
    table_free(&vocab->token_to_id);
    table_free(&vocab->merge_rank);
    free(vocab);
}

void ds41_vocab_tokenize(const ds41_vocab *vocab,
                        const char *text,
                        size_t len,
                        ds41_tokens *tokens) {
    if (text) bpe_tokenize_text(vocab, text, len, tokens);
}

size_t ds41_last_piece_start(const char *text, size_t len) {
    uint64_t start = 0;
    pre_tokenize(text, len, [&](uint64_t begin, uint64_t) { start = begin; });
    return (size_t)start;
}

void ds41_tokenize_text(ds41_engine *engine,
                       const char *text,
                       size_t len,
                       ds41_tokens *tokens) {
    ds41_vocab_tokenize(engine->vocab, text, len, tokens);
}

static bool special_token_at(const ds41_vocab *vocab, const char *p,
                             size_t avail, bool grounding, int *token,
                             size_t *len) {
    struct special {
        const char *text;
        int token;
    } specials[] = {
        {"<｜begin▁of▁sentence｜>", vocab->bos_id},
        {"<｜end▁of▁sentence｜>",   vocab->eos_id},
        {"<｜System｜>",            vocab->system_id},
        {"<｜User｜>",              vocab->user_id},
        {"<｜Assistant｜>",         vocab->assistant_id},
        {"<think>",                vocab->think_start_id},
        {"</think>",               vocab->think_end_id},
        {"｜DSML｜",                vocab->dsml_id},
        /* Image content parts; the chat template rejects it in text. */
        {"<｜deepseek_image｜>",    vocab->image_id},
    };

    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++) {
        size_t n = strlen(specials[i].text);
        if (n <= avail && !memcmp(p, specials[i].text, n)) {
            *token = specials[i].token;
            *len = n;
            return true;
        }
    }
    for (size_t i = 0; grounding && i < 8; i++) {
        size_t n = strlen(kGroundingMarkers[i]);
        if (vocab->grounding_id[i] >= 0 && n <= avail &&
            !memcmp(p, kGroundingMarkers[i], n)) {
            *token = vocab->grounding_id[i];
            *len = n;
            return true;
        }
    }
    return false;
}

static void tokenize_rendered_chat_vocab(const ds41_vocab *vocab, const char *text,
                                         size_t text_len,
                                         token_vec *out,
                                         const ds41_text_span *literal,
                                         size_t n_literal, bool grounding) {
    if (!text) return;

    const char *span = text;
    const char *p = text;
    const char *end = text + text_len;
    size_t next = 0; /* first literal range that may reach past p */
    while (p < end) {
        int token = -1;
        size_t len = 0;
        if (special_token_at(vocab, p, (size_t)(end - p), grounding, &token,
                             &len)) {
            /* Request text spells control tokens as characters. */
            const size_t at = (size_t)(p - text);
            while (next < n_literal &&
                   literal[next].offset + literal[next].size <= at)
                next++;
            if (next < n_literal && literal[next].offset < at + len) {
                p++;
                continue;
            }
            bpe_tokenize_text(vocab, span, (uint64_t)(p - span), out);
            token_vec_push(out, token);
            p += len;
            span = p;
            continue;
        }
        p++;
    }
    bpe_tokenize_text(vocab, span, (uint64_t)(p - span), out);
}

void ds41_vocab_tokenize_rendered_chat(const ds41_vocab *vocab,
                                      const char *text,
                                      size_t len,
                                      ds41_tokens *tokens,
                                      const ds41_text_span *literal,
                                      size_t n_literal, bool grounding) {
    tokenize_rendered_chat_vocab(vocab, text, len, tokens, literal, n_literal,
                                 grounding);
}

static uint32_t utf8_decode_one(const char *s, uint64_t len, uint64_t *pos) {
    const uint8_t c = (uint8_t)s[*pos];
    if (c < 0x80 || *pos + 1 >= len) {
        (*pos)++;
        return c;
    }
    if ((c & 0xe0) == 0xc0 && *pos + 1 < len) {
        uint32_t cp = ((uint32_t)(c & 0x1f) << 6) | ((uint8_t)s[*pos + 1] & 0x3f);
        *pos += 2;
        return cp;
    }
    if ((c & 0xf0) == 0xe0 && *pos + 2 < len) {
        uint32_t cp = ((uint32_t)(c & 0x0f) << 12) |
                      ((uint32_t)((uint8_t)s[*pos + 1] & 0x3f) << 6) |
                      ((uint8_t)s[*pos + 2] & 0x3f);
        *pos += 3;
        return cp;
    }
    if ((c & 0xf8) == 0xf0 && *pos + 3 < len) {
        uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                      ((uint32_t)((uint8_t)s[*pos + 1] & 0x3f) << 12) |
                      ((uint32_t)((uint8_t)s[*pos + 2] & 0x3f) << 6) |
                      ((uint8_t)s[*pos + 3] & 0x3f);
        *pos += 4;
        return cp;
    }
    (*pos)++;
    return c;
}

static int gpt2_codepoint_to_byte(uint32_t cp) {
    if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) {
        return (int)cp;
    }

    uint32_t n = 0;
    for (uint32_t b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174)) {
            continue;
        }
        if (cp == 256 + n) return (int)b;
        n++;
    }
    return -1;
}

static bool vocab_token_is_literal_special(ds41_string_view s) {
    const unsigned char bar[] = {0xef, 0xbd, 0x9c}; /* U+FF5C fullwidth vertical bar. */
    if (s.len < sizeof(bar)) return false;
    for (uint64_t i = 0; i + sizeof(bar) <= s.len; i++) {
        if (!memcmp(s.ptr + i, bar, sizeof(bar))) return true;
    }
    return false;
}

char *ds41_vocab_token_text(const ds41_vocab *vocab,
                           int token,
                           size_t *len) {
    if (token < 0 || token >= vocab->n_vocab) {
        if (len) *len = 0;
        auto *out = static_cast<char *>(tokenizer_malloc(1));
        out[0] = '\0';
        return out;
    }

    ds41_string_view s = vocab->token[token];
    auto *out =
        static_cast<char *>(tokenizer_malloc(static_cast<size_t>(s.len) + 1));
    if (vocab_token_is_literal_special(s)) {
        memcpy(out, s.ptr, (size_t)s.len);
        out[s.len] = '\0';
        if (len) *len = (size_t)s.len;
        return out;
    }

    size_t n = 0;
    uint64_t pos = 0;
    while (pos < s.len) {
        uint32_t cp = utf8_decode_one(s.ptr, s.len, &pos);
        int b = gpt2_codepoint_to_byte(cp);
        if (b >= 0) out[n++] = (char)b;
    }
    out[n] = '\0';
    if (len) *len = n;
    return out;
}

int ds41_vocab_size(const ds41_vocab *vocab) {
    return vocab ? vocab->n_vocab : 0;
}

int ds41_vocab_eos(const ds41_vocab *vocab) {
    return vocab ? vocab->eos_id : -1;
}

int ds41_vocab_think_end(const ds41_vocab *vocab) {
    return vocab ? vocab->think_end_id : -1;
}

bool ds41_vocab_is_stop(const ds41_vocab *vocab, int token) {
    return vocab && token == vocab->eos_id;
}

void ds41_tokenize_rendered_chat(ds41_engine *engine,
                                const char *text,
                                size_t len,
                                ds41_tokens *tokens,
                                const ds41_text_span *literal,
                                size_t n_literal, bool grounding) {
    ds41_vocab_tokenize_rendered_chat(engine->vocab, text, len, tokens, literal,
                                      n_literal, grounding);
}

char *ds41_token_text(ds41_engine *engine, int token, size_t *length) {
    return ds41_vocab_token_text(engine->vocab, token, length);
}

int ds41_token_eos(const ds41_engine *engine) {
    return ds41_vocab_eos(engine ? engine->vocab : nullptr);
}

bool ds41_token_is_stop(const ds41_engine *engine, int token) {
    return engine && ds41_vocab_is_stop(engine->vocab, token);
}
