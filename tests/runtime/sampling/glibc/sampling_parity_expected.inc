// Each sampling API's outcome count and FNV-1a digest with glibc's exp and
// log, in the order sampling_parity_test produces them. They were recorded
// from the frozen copy of the C++ sampler the Rust one replaced, while every
// outcome of the Rust sampler still matched it, before that copy was
// retired. Record them again with `sampling_parity_test --record` only for an
// intended numeric change, with evidence in the pull request.
// clang-format off
const std::tuple<const char*, std::size_t, std::uint64_t> kDigests[] = {
    {"BuildDistribution", 1596, 0xde2b3c03ef5065e7ULL},
    {"CollectLogprobs", 2058, 0x6b0877c4ec75ed41ULL},
    {"CollectLogprobs(free)", 600, 0xcc8b15c3edbec890ULL},
    {"Distribution", 6936, 0xde5496b825c19142ULL},
    {"Distribution(lazy grammar)", 1, 0x266e9002661258a9ULL},
    {"Distribution(token_ids)", 6936, 0xcbb95c3d6b221a9aULL},
    {"Distribution(token_ids, out of vocabulary)", 1, 0x164e1fe5d3ddac9dULL},
    {"DistributionFromCandidates", 6336, 0xeaed729ab9570926ULL},
    {"NextRandom/Uniform", 600, 0x2668ee1bc1742a89ULL},
    {"Sample", 6936, 0x70fbd1cae51f7e12ULL},
    {"Sample(concurrent whole rows)", 2, 0x502828fe789241dbULL},
    {"SampleLogits", 600, 0x0429bc29f3747f43ULL},
    {"SampleResidual", 6936, 0xa5e9a4403a158abeULL},
    {"SampleResidual(free)", 600, 0xd90951cced23ddd5ULL},
    {"SamplingDistribution", 600, 0x71bb99a9a7b1cd8dULL},
    {"SamplingDistribution(no rng)", 600, 0x1ee01188d79c62d5ULL},
    {"TryDistributionFromCandidates", 6336, 0xd650fcedd9517d8aULL},
    {"TryDistributionFromCandidates(grammar)", 600, 0xf70c81da89160e9cULL},
    {"TryDistributionFromCandidates(lazy grammar)", 1, 0x5c897cdc23dc81b9ULL},
    {"TryDistributionFromCandidates(out of vocabulary)", 1, 0x164e1fe5d3ddac9dULL},
};
// clang-format on
