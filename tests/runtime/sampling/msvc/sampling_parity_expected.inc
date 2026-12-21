// Each sampling API's outcome count and FNV-1a digest with the MSVC CRT's exp
// and log, in the order sampling_parity_test produces them. The 13 that equal
// glibc's were recorded from the frozen copy of the C++ sampler the Rust one
// replaced; the other 7 come from the Windows check-pr job of the pull
// request that retired it, where the Rust sampler had matched that copy on
// main. On x64 the CRT uses FMA3 in exp and log when the CPU has it, so this
// table holds for such CPUs only; there is no recorded table without FMA3.
// Record them again with `sampling_parity_test --record` only for an intended
// numeric change, with evidence in the pull request.
// clang-format off
const Recorded kMsvc[] = {
    {"BuildDistribution", 1596, 0xd586e7b8e22fabd8ULL},
    {"CollectLogprobs", 2058, 0x056605fe9dbd0c48ULL},
    {"CollectLogprobs(free)", 600, 0xcc8b15c3edbec890ULL},
    {"Distribution", 6936, 0xb20747a3797bb1a1ULL},
    {"Distribution(lazy grammar)", 1, 0x266e9002661258a9ULL},
    {"Distribution(token_ids)", 6936, 0x1e0519658e425ce7ULL},
    {"Distribution(token_ids, out of vocabulary)", 1, 0x164e1fe5d3ddac9dULL},
    {"DistributionFromCandidates", 6336, 0x4862bd5111d7fcc9ULL},
    {"NextRandom/Uniform", 600, 0x2668ee1bc1742a89ULL},
    {"Sample", 6936, 0x70fbd1cae51f7e12ULL},
    {"Sample(concurrent whole rows)", 2, 0x502828fe789241dbULL},
    {"SampleLogits", 600, 0x0429bc29f3747f43ULL},
    {"SampleResidual", 6936, 0xa5e9a4403a158abeULL},
    {"SampleResidual(free)", 600, 0xd90951cced23ddd5ULL},
    {"SamplingDistribution", 600, 0x71bb99a9a7b1cd8dULL},
    {"SamplingDistribution(no rng)", 600, 0x1ee01188d79c62d5ULL},
    {"TryDistributionFromCandidates", 6336, 0xa1fa5054d669b90dULL},
    {"TryDistributionFromCandidates(grammar)", 600, 0xacece2533fcac1b1ULL},
    {"TryDistributionFromCandidates(lazy grammar)", 1, 0x5c897cdc23dc81b9ULL},
    {"TryDistributionFromCandidates(out of vocabulary)", 1, 0x164e1fe5d3ddac9dULL},
};
const RecordedTable kTables[] = {
    {"MSVC CRT exp and log", kMsvc},
};
// clang-format on
