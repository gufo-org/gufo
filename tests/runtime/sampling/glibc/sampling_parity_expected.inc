// Each sampling API's outcome count and FNV-1a digest with glibc's exp and
// log, in the order sampling_parity_test produces them. glibc picks its FMA
// implementation of exp and log on CPUs with FMA and AVX2, and a baseline one
// otherwise; the two round some results differently, so each has a table.
// Both were recorded from the frozen copy of the C++ sampler the Rust one
// replaced, while every outcome of the Rust sampler still matched it, before
// that copy was retired; the baseline table with
// GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA. Record them again with
// `sampling_parity_test --record` (and with that setting) only for an
// intended numeric change, with evidence in the pull request.
// clang-format off
const Recorded kGlibcFma[] = {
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
const Recorded kGlibcBaseline[] = {
    {"BuildDistribution", 1596, 0xf44974eb8b8ab7e3ULL},
    {"CollectLogprobs", 2058, 0xadf9830e6b98f4ebULL},
    {"CollectLogprobs(free)", 600, 0xcc8b15c3edbec890ULL},
    {"Distribution", 6936, 0x50956f72697c7aa3ULL},
    {"Distribution(lazy grammar)", 1, 0x266e9002661258a9ULL},
    {"Distribution(token_ids)", 6936, 0x4a6b9031002647d2ULL},
    {"Distribution(token_ids, out of vocabulary)", 1, 0x164e1fe5d3ddac9dULL},
    {"DistributionFromCandidates", 6336, 0x8adaf591ac9eab8cULL},
    {"NextRandom/Uniform", 600, 0x2668ee1bc1742a89ULL},
    {"Sample", 6936, 0x70fbd1cae51f7e12ULL},
    {"Sample(concurrent whole rows)", 2, 0x502828fe789241dbULL},
    {"SampleLogits", 600, 0x0429bc29f3747f43ULL},
    {"SampleResidual", 6936, 0xa5e9a4403a158abeULL},
    {"SampleResidual(free)", 600, 0xd90951cced23ddd5ULL},
    {"SamplingDistribution", 600, 0x71bb99a9a7b1cd8dULL},
    {"SamplingDistribution(no rng)", 600, 0x1ee01188d79c62d5ULL},
    {"TryDistributionFromCandidates", 6336, 0xdcbea2e4baafde68ULL},
    {"TryDistributionFromCandidates(grammar)", 600, 0xf70c81da89160e9cULL},
    {"TryDistributionFromCandidates(lazy grammar)", 1, 0x5c897cdc23dc81b9ULL},
    {"TryDistributionFromCandidates(out of vocabulary)", 1, 0x164e1fe5d3ddac9dULL},
};
const RecordedTable kTables[] = {
    {"glibc, FMA exp and log", kGlibcFma},
    {"glibc, baseline exp and log", kGlibcBaseline},
};
// clang-format on
