// A wave's share of one weight row in each block format, and of its Q8_1
// input, for the launches whose waves stay (moe_fused.hip.cpp,
// dense_fused.hip.cpp). Included inside their anonymous namespaces.

/// Nothing reads these weights again in this step: nontemporal loads leave the
/// 32 MiB cache to the weights read ahead for the next launches.
template<class T>
__device__ __forceinline__ T Stream(const void* p) {
  return __builtin_nontemporal_load(static_cast<const T*>(p));
}
template<int kWords, int kAlign>
using Words =
    uint32_t __attribute__((ext_vector_type(kWords), aligned(kAlign)));
using Word2 = uint32_t __attribute__((aligned(2)));

/// The signed bytes of `b` with the unsigned or signed ones of `a`, added to
/// `sum`.
__device__ __forceinline__ int Dot(uint32_t a, uint32_t b, int sum) {
  return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
}
__device__ __forceinline__ float Fma(float a, float b, float c) {
#pragma clang fp reassociate(off) contract(off)
  float r = __builtin_fmaf(a, b, c);
  asm("" : "+v"(r));
  return r;
}
__device__ __forceinline__ float Mul(float a, float b) {
#pragma clang fp reassociate(off) contract(off)
  float r = a * b;
  asm("" : "+v"(r));
  return r;
}

// One lane's share of a weight row and of its Q8_1 input, step by step in the
// order of the vec_dot_*_q8_1 loops of the separate kernels (lane l and step s
// read block l / kLanes + s * (32 / kLanes)). Add spells out the rounding
// those kernels compile to: left to fast-math it follows from unrelated code
// and changes last bits.
template<ggml_type kType>
struct Format;

/// Two of a Q4_K or Q5_K block's eight pairs of scale and minimum.
struct ScalePair {
  int scale[2];
  int minimum[2];
  __device__ __forceinline__ ScalePair(Words<4, 16> header, int pair) {
    // header: d and dmin, then the twelve bytes of six-bit values.
    const uint32_t shift = 16 * (pair & 1);
    const uint32_t lo = header[1] >> shift;
    const uint32_t mid = header[2] >> shift;
    const uint32_t hi = header[3] >> shift;
    const uint32_t s =
        pair < 2 ? lo & 0x3f3f : (hi & 0x0f0f) | ((lo & 0xc0c0) >> 2);
    const uint32_t m =
        pair < 2 ? mid & 0x3f3f : ((hi >> 4) & 0x0f0f) | ((mid & 0xc0c0) >> 2);
    scale[0] = s & 0xff;
    scale[1] = (s >> 8) & 0xff;
    minimum[0] = m & 0xff;
    minimum[1] = (m >> 8) & 0xff;
  }
};
__device__ __forceinline__ float HalfOf(uint32_t bits) {
  return __half2float(__builtin_bit_cast(half2, bits).x);
}

/// The input of Q4_K and Q5_K: a lane multiplies two words of 32 codes with
/// the low and the high nibbles of two words.
struct NibbleInput {
  uint32_t x[2][2];
  float d[2];
  __device__ __forceinline__ void Load(const block_q8_1* row, int lane,
                                       int step) {
    const block_q8_1* b =
        row + (lane / 16 + 2 * step) * 8 + lane % 16 / 4 * 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto* codes = reinterpret_cast<const uint32_t*>(b[i].qs);
      x[i][0] = codes[lane % 4];
      x[i][1] = codes[lane % 4 + 4];
      d[i] = __low2float(b[i].ds);
    }
  }
  /// Of the codes that share an input scale.
  __device__ __forceinline__ int Sum(int i) const {
    return Dot(0x01010101, x[i][1], Dot(0x01010101, x[i][0], 0));
  }
};

template<>
struct Format<GGML_TYPE_Q4_K> {
  using Block = block_q4_K;
  using Input = NibbleInput;
  static constexpr int kValues = QK_K;
  static constexpr int kLanes = 16;
  Words<4, 16> header;
  uint32_t v[2];

  __device__ __forceinline__ void Load(const Block* w, int lane) {
    const uint8_t* codes = w->qs + lane % 16 / 4 * 32 + lane % 4 * 4;
    header = Stream<Words<4, 16>>(w);
    v[0] = Stream<uint32_t>(codes);
    v[1] = Stream<uint32_t>(codes + 16);
  }
  __device__ __forceinline__ float Add(float tmp, const Input& in,
                                       int lane) const {
    const ScalePair pair(header, lane % 16 / 4);
    float p[2], m[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int dot =
          Dot((v[1] >> (4 * i)) & 0x0f0f0f0f, in.x[i][1],
              Dot((v[0] >> (4 * i)) & 0x0f0f0f0f, in.x[i][0], 0));
      p[i] = static_cast<float>(dot * pair.scale[i]);
      m[i] = static_cast<float>(in.Sum(i) * pair.minimum[i]);
    }
    const float sumd = Fma(in.d[1], p[1], Mul(in.d[0], p[0]));
    const float summ = Fma(in.d[1], m[1], Mul(in.d[0], m[0]));
    tmp = Fma(sumd, HalfOf(header[0]), tmp);
    return Fma(-summ, HalfOf(header[0] >> 16), tmp);
  }
};

template<>
struct Format<GGML_TYPE_Q5_K> {
  using Block = block_q5_K;
  using Input = NibbleInput;
  static constexpr int kValues = QK_K;
  static constexpr int kLanes = 16;
  Words<4, 16> header;
  uint32_t v[2];
  uint32_t h[2];

  __device__ __forceinline__ void Load(const Block* w, int lane) {
    const uint8_t* codes = w->qs + lane % 16 / 4 * 32 + lane % 4 * 4;
    const uint8_t* high = w->qh + lane % 4 * 4;
    header = Stream<Words<4, 16>>(w);
    h[0] = Stream<uint32_t>(high);
    h[1] = Stream<uint32_t>(high + 16);
    v[0] = Stream<uint32_t>(codes);
    v[1] = Stream<uint32_t>(codes + 16);
  }
  __device__ __forceinline__ float Add(float tmp, const Input& in,
                                       int lane) const {
    const int part = lane % 16 / 4;
    const ScalePair pair(header, part);
    float p[2], m[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto code = [&](int w) {
        return ((v[w] >> (4 * i)) & 0x0f0f0f0f) |
               (((h[w] >> (2 * part + i)) & 0x01010101) << 4);
      };
      const int dot = Dot(code(0), in.x[i][0], Dot(code(1), in.x[i][1], 0));
      p[i] = static_cast<float>(dot * pair.scale[i]);
      m[i] = static_cast<float>(in.Sum(i) * pair.minimum[i]);
    }
    const float sumd = Fma(in.d[1], p[1], Mul(in.d[0], p[0]));
    const float summ = Fma(in.d[1], m[1], Mul(in.d[0], m[0]));
    tmp = Fma(sumd, HalfOf(header[0]), tmp);
    return Fma(-summ, HalfOf(header[0] >> 16), tmp);
  }
};

template<>
struct Format<GGML_TYPE_Q6_K> {
  using Block = block_q6_K;
  static constexpr int kValues = QK_K;
  static constexpr int kLanes = 32;
  uint32_t v;
  uint32_t h;
  int8_t scale[2];
  half d;

  struct Input {
    uint32_t x[2];
    float d[2];
    __device__ __forceinline__ void Load(const block_q8_1* row, int lane,
                                         int step) {
      const block_q8_1* b = row + step * 8 + lane / 16 * 4 + lane % 16 / 8;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        x[i] = reinterpret_cast<const uint32_t*>(b[2 * i].qs)[lane % 8];
        d[i] = __low2float(b[2 * i].ds);
      }
    }
  };

  __device__ __forceinline__ void Load(const Block* w, int lane) {
    v = Stream<Word2>(w->ql + 4 * lane);
    h = Stream<Word2>(w->qh + 4 * (lane / 16 * 8 + lane % 8));
    const int at = lane / 16 * 8 + lane % 16 / 4;
    scale[0] = Stream<int8_t>(w->scales + at);
    scale[1] = Stream<int8_t>(w->scales + at + 4);
    d = __builtin_bit_cast(half, Stream<uint16_t>(&w->d));
  }
  __device__ __forceinline__ float Add(float tmp, const Input& in,
                                       int lane) const {
    const uint32_t high = h >> (lane % 16 / 8 * 2);
    float p[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t code = ((v >> (4 * i)) & 0x0f0f0f0f) |
                            (((high >> (4 * i)) & 0x03030303) << 4);
      // Each byte less 32: 96 more is in [96, 159], and the sign bit flips.
      const uint32_t less = (code + 0x60606060u) ^ 0x80808080u;
      p[i] = static_cast<float>(Dot(less, in.x[i], 0) * scale[i]);
    }
    const float sum = Fma(p[1], in.d[1], Mul(in.d[0], p[0]));
    return Fma(sum, __half2float(d), tmp);
  }
};

template<>
struct Format<GGML_TYPE_Q5_1> {
  using Block = block_q5_1;
  static constexpr int kValues = QK5_1;
  static constexpr int kLanes = 2;
  Words<2, 8> header;  // d and m, the high bits
  Words<2, 8> v;

  struct Input {
    uint32_t x[2][2];
    half2 ds;
    __device__ __forceinline__ void Load(const block_q8_1* row, int lane,
                                         int step) {
      const block_q8_1& b = row[lane / 2 + 16 * step];
      const auto* codes = reinterpret_cast<const uint32_t*>(b.qs);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        x[i][0] = codes[lane % 2 * 2 + i];
        x[i][1] = codes[lane % 2 * 2 + i + 4];
      }
      ds = b.ds;
    }
  };

  __device__ __forceinline__ void Load(const Block* w, int lane) {
    header = Stream<Words<2, 8>>(w);
    v = Stream<Words<2, 8>>(w->qs + lane % 2 * 8);
  }
  __device__ __forceinline__ float Add(float tmp, const Input& in,
                                       int lane) const {
    int dot = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      // Four high bits spread over the bytes: a nibble times this constant
      // carries into no other selected bit.
      const uint32_t bits = header[1] >> (4 * (lane % 2 * 2 + i));
      const uint32_t lo = ((bits & 15u) * 0x00204081u) & 0x01010101u;
      const uint32_t hi = (((bits >> 16) & 15u) * 0x00204081u) & 0x01010101u;
      dot = Dot((v[i] & 0x0f0f0f0f) | (lo << 4), in.x[i][0], dot);
      dot = Dot(((v[i] >> 4) & 0x0f0f0f0f) | (hi << 4), in.x[i][1], dot);
    }
    const half2 scaled = __hmul2(__builtin_bit_cast(half2, header[0]), in.ds);
    tmp = Fma(__half2float(scaled.y), 0.5f, tmp);
    return Fma(static_cast<float>(dot), __half2float(scaled.x), tmp);
  }
};

template<>
struct Format<GGML_TYPE_Q8_0> {
  using Block = block_q8_0;
  static constexpr int kValues = QK8_0;
  static constexpr int kLanes = 4;
  Words<2, 2> v;
  half d;

  struct Input {
    uint32_t x[2];
    float d;
    __device__ __forceinline__ void Load(const block_q8_1* row, int lane,
                                         int step) {
      const block_q8_1& b = row[lane / 4 + 8 * step];
      __builtin_memcpy(x, b.qs + lane % 4 * 8, sizeof(x));
      d = __low2float(b.ds);
    }
  };

  __device__ __forceinline__ void Load(const Block* w, int lane) {
    v = Stream<Words<2, 2>>(w->qs + lane % 4 * 8);
    d = __builtin_bit_cast(half, Stream<uint16_t>(&w->d));
  }
  __device__ __forceinline__ float Add(float tmp, const Input& in, int) const {
    const int dot = Dot(v[1], in.x[1], Dot(v[0], in.x[0], 0));
    return Fma(Mul(__half2float(d), static_cast<float>(dot)), in.d, tmp);
  }
  /// The same with the input's scale rounded first, as mul_mat_vec_q8 compiles
  /// its gate.
  __device__ __forceinline__ float AddGate(float tmp, const Input& in) const {
    const int dot = Dot(v[1], in.x[1], Dot(v[0], in.x[0], 0));
    return Fma(Mul(in.d, static_cast<float>(dot)), __half2float(d), tmp);
  }
};

/// A lane's share of one weight row of kColumns values, and of its input.
template<ggml_type kType, int kColumns>
struct Row {
  using F = Format<kType>;
  static constexpr int kBlocks = kColumns / F::kValues;
  static constexpr int kStep = 32 / F::kLanes;  // blocks
  static constexpr int kSteps = (kBlocks + kStep - 1) / kStep;
  static constexpr int kBytes = kBlocks * sizeof(typename F::Block);
  /// Whether the lane has a block in this step: the last one may be short.
  __device__ __forceinline__ static bool Has(int lane, int step) {
    if constexpr (kBlocks % kStep == 0)
      return true;
    else
      return step < kSteps - 1 || lane / F::kLanes < kBlocks % kStep;
  }

  F part[kSteps];

  __device__ __forceinline__ void Load(const void* weights, size_t row,
                                       int lane) {
    const auto* w =
        static_cast<const typename F::Block*>(weights) + row * kBlocks;
#pragma unroll
    for (int s = 0; s < kSteps; ++s)
      if (Has(lane, s))
        part[s].Load(w + lane / F::kLanes + s * kStep, lane);
  }
};
template<ggml_type kType, int kColumns>
struct RowInput {
  using R = Row<kType, kColumns>;
  typename Format<kType>::Input part[R::kSteps];
  __device__ __forceinline__ void Load(const block_q8_1* row, int lane) {
#pragma unroll
    for (int s = 0; s < R::kSteps; ++s)
      if (R::Has(lane, s))
        part[s].Load(row, lane, s);
  }
};
