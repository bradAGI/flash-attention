Re-reviewed at `9eef5420`: the six new commits on top of the ones from `review/pr3341`. The code changes look good, and the rebase is clean. One thing is left before merge: the new head_dim 64 tests fail.

**To fix: the new head_dim 64 GQA tests fail** (GB300; 6 GPU cases and 4 config cases). The routing is right, the tests are not:
- `test_mla_hdim64_gqa_decode_kb64` does not remove `FLASH_ATTENTION_MLA_1CTA`, which `conftest.py` sets to 0, so every case runs or asks for 2CTA. Add the `monkeypatch.delenv` the other MLA decode tests in this file use.
- Its `num_splits=1` case has 16 tiles. Unsplit calls leave 2CTA only past one wave (more than 76 tiles on GB300), so 2CTA is the right choice there. Batch 32 (128 tiles) is past one wave on all three SKUs.
- `test_single_token_gqa_decode_kernel` passes `requested_num_splits=0`. At the selector, auto split is `None`; the interface converts 0 to it.

With these three changes all 22 cases pass on GB300. They are one test-only commit on top of your head, on the branch `review/pr3341-r2`, ready to cherry-pick.

**Also:** the PR description still says the existing `hdim=64` MLA routing is untouched. Please correct that line.

**Earlier findings:** 1-4 and 6-8 are fixed. 5 needs only the test and description changes above. 9 is done apart from those tests, and `tile_mn` from 10 now raises.

**What we checked**
- V descriptor (finding 7): it follows the standard kernel, and the workspace bound covers the 2CTA grid. In 12 configurations with 40 to 96 sequences of mixed lengths, including empty ones, NaN and Inf in unused K and V rows leave O and LSE bit-identical to the clean run, for both kernels, split and unsplit.
- Its cost: none measurable on longer contexts; 4-8% on short varlen calls with many sequences (for example 64 sequences with Sq 64, Sk 256). That is fine.
- The 100 existing kernels these commits could affect are byte-identical.
- The other 111 tests in `test_flash_attn_hd512_sm100.py` and the 2CTA MLA disk-cache and O-store tests pass.

We ran only the tests these commits affect, on GB300. The stress, timing and byte-identity checks ran just before the rebase, which did not change the code.
