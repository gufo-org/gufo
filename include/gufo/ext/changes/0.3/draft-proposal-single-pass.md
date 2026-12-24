# Single-pass draft proposals

Additive: `speculative::DraftProposal` gains `bool single_pass{false}`. A draft
backend whose `ProposeBatch` planned the batch's rows as one target pass sets
it, and `SpeculativeVerifier::VerifyBatch` then verifies the proposal's rows
together. Without it, a request that has accepted fewer than half of its
drafts still verifies in chunks of two rows while four or more requests are
pending.

Migration: none.
