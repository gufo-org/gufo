# Flash-Next DFlash2 drafts from the weight source's draft head

`ext::qwen::qwen4exp::WeightSource::DraftHead`
(`src/families/qwen/qwen4exp_engine/weight_source.hpp`) is now also called
when a DFlash2 drafter is loaded (`ModelOptions::dflash_model_path`) and the
output head has format_state: the drafter scores that Q8_0 copy. A source
whose head has format_state must keep the copy for DFlash2 loads as it does
for MTP loads; without it the load fails with the source's error.

A BF16 token embedding no longer refuses DFlash2: the engine keeps a Q8_0 copy
of it for the drafter and the trunk still embeds from the BF16 rows.

Migration: none for GGUF sources. A source with format_state heads returns its
Q8_0 copy from DraftHead on DFlash2 loads.
