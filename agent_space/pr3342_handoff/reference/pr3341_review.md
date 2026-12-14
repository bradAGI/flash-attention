# Review: head_dim=512 forward and (128, 512) GQA MLA decode (PR 3341)

Reviewed at `b88b0d77`, on GB300 (SM103). Line numbers refer to that commit.

*Edited: finding 5 is no longer blocking, and the branch no longer reverts that route.*

The design works for us: prefill through the 2CTA MLA kernel with `separate_kv`, and decode / split-KV in a new 1CTA kernel.
The new kernels are fast and their synchronization holds up. Four problems need fixing before merge: three give wrong
results and one breaks existing MLA calls. Fixes and tests for them are on the branch `review/pr3341`, one commit per topic, ready to cherry-pick.

Scope: we are treating this PR as the forward only. Backward, fp8, sliding window and softcap at head_dim 512 are not needed here.

| # | | Finding | On the branch |
|---|---|---|---|
| 1 | Blocking | Existing 2CTA MLA calls raise `TypeError` when the kernel comes from the disk cache | fix + test |
| 2 | Blocking | 2CTA, `cu_seqlens_q`, heads not packed: O overwrites the next sequence | fix + test (same patch as #3375) |
| 3 | Blocking | 1CTA split-KV with a learnable sink: O partial of an empty split is never written | fix + test |
| 4 | Blocking | Caller `scheduler_metadata` with split-KV: wrong O and LSE | fix + test |
| 5 | Should fix | Existing head_dim 64 GQA decode moves to a different kernel: faster in most cases, but untested and not described | no |
| 6 | Should fix | 1CTA hides NaN inputs by writing O = 0 | fix + test |
| 7 | Should fix | Varlen KV: NaN/Inf in unused V rows reaches O | expected-failure tests only |
| 8 | Should fix | `requires_grad` inputs: forward runs, `backward()` fails with a bare assertion | no |
| 9 | Should fix | Test coverage and tolerances | partly |
| 10 | Optional | `tile_mn` ignored, code structure, comments | no |

## Blocking

### 1. Existing 2CTA MLA calls fail from the disk cache (`interface.py:1784`)

`FlashAttentionMLAForwardSm100` now takes `aux_data`, but the existing `qv` call does not pass it. A kernel compiled in the same process
fills in the default argument; one loaded from disk cannot. With `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1`, every 2CTA MLA call therefore
raises `TypeError: Expects 21 parameters` from the second process on. The base commit is fine.

On this PR merged with `main`, 1,420 tests in `test_flash_attn_mla.py` fail this way with the two-pass workflow from CLAUDE.md. A single
uncached run passes, which is why it is easy to miss. The fix passes `AuxData()` in that call.

### 2. 2CTA: O store runs past its sequence (`flash_fwd_mla_sm100.py:136`)

With `cu_seqlens_q` and heads that are not packed (8/8, 6/2, or `pack_gqa=False`), the TMA store writes full 64-row boxes. A tile that
passes the end of its sequence overwrites the first O rows of the next one. The result is silent and varies between runs; LSE is correct.
The ragged TMA store that prevents this needs `pack_gqa`.

The bug is already on `main` for `qv` calls, so the fix is its own PR, #3375. This PR exposes it through the standard API. Once #3375
merges, the first commit of the branch drops out when you rebase.

### 3. 1CTA: empty split 0 with a learnable sink (`flash_fwd_hd512_sm100.py:1884-1899`)

Split 0 owns the sink, so its LSE is finite even when the tile has no KV work. The kernel stores that LSE but not O, and the combine
kernel then reads uninitialized memory. It happens whenever a row has no visible keys, for example causal with Sq > Sk, or an empty sequence.

Call the parent's `store_empty_split`, which handles this. The `not self.is_split_kv` branch below it can go: `has_kv_work` is always true
without split-KV.

### 4. Caller-supplied `scheduler_metadata` (`interface.py:1153`)

The hd512 kernels run `num_splits` splits for every sequence, but the combine uses the caller's smaller per-batch counts and drops the other
partials. O and LSE are wrong, with no error. The branch ignores the metadata for hd512.

## Should fix

### 5. Existing MLA decode is rerouted (`config.py:2646`)

`can_use_mla_kb64` lost its `num_heads_kv == 1` condition for every head dim, so 16-bit single-token decode with several KV heads now runs
the kb64 kernel at head_dim 64, and without a rope part too. Of 120,000 random MLA configs, 7,453 change kernel, all of this kind; no
standard-attention config does.

We timed the change and it is mostly a speedup, so please keep it; the numbers are in the comment below. What it still needs is tests, and
a correction to the PR description, which says this routing is untouched.

### 6. 1CTA writes O = 0 for NaN inputs (`flash_fwd_hd512_sm100.py:1831-1836`)

`zero_O` is also set when `row_sum` is NaN, so a NaN in Q or K gives a clean-looking zero. The 2CTA path and the other head dims return NaN.
Zero only fully masked rows: `row_sum == 0.0`, tested before the sink is added.

### 7. Unused V rows with varlen KV (`flash_fwd_hd512_sm100.py:1081`, `flash_fwd_mla_sm100.py:616`)

TMA loads the whole last V tile, and P = 0 times NaN is NaN, so NaN or Inf past `seqused_k` reaches O on both paths. The module docstring says
this is safe, but that holds only for fully masked rows.

Please match the standard kernel, which bounds the V descriptor per tile. See `ragged_tma_V` in `flash_fwd_sm100.py:892`; the interface already
allocates `tensormap_workspace` for hd512 calls, and nothing uses it. The tests on the branch are strict xfail: remove the marker with the fix.

Paged KV needs no change. Finite padding inside a used page is the documented contract there.

### 8. Inputs that require grad

`flash_attn_func(...)` succeeds at head_dim 512 and `backward()` then fails on a bare assertion (`flash_bwd_sm100.py:262`). Before this PR
the forward call was rejected. Please raise a `ValueError` in the forward that says backward is not supported.

### 9. Tests

The PR's tests pass, but they do not catch findings 1-4 or 6. The branch adds a test for each of those, and covers the first
two items below. The rest are open.

- The 1CTA kernel never runs with more than one M block or with unpacked heads.
- LSE is checked only for dense inputs, and the sink test only checks `isfinite`.
- Tolerances are too loose with flat random logits: at Sk = 8192 the dense test still passes if the last 64 keys are dropped, and so does
  the (128, 512) test at Sk = 2048. Peaked logits and an error relative to the output catch this.
- `test_hd512_mm_prefix_mask_mod` `[12, 19]` is listed as 1CTA but runs the 2CTA kernel, so no varlen `mask_mod` case covers 1CTA.
- The tests do not support the fake-tensor compile pass (`maybe_fake_tensor_mode`; see "Fast two-pass testing" in CLAUDE.md).

## Optional

- `tile_mn` is silently ignored for hd512. Raise if it does not match the selected tile.
- `config.py:1904`: move the inline hd512 block of `_select_fwd_config` into its own function. The softcap, `score_mod` and local checks are
  in both `validate_fwd_config` and `interface.py:983`; one place is enough.
- `interface.py`: the 2CTA hd512 compile and call branches repeat the MLA ones with `q` passed as `qv`. They could share one.
- `interface.py:1298`: the compile key leaves out `num_head_kv` for hd512, though both constructors take it. That is safe today: the PTX is
  identical for 1, 2 and 5 KV heads in 12 mode and head-ratio combinations. Add a comment, or drop the argument.
- `flash_fwd_hd512_sm100.py:13`: the exchange buffers take more than the ~8 KB stated; `sX` alone is 16 KB.
- `flash_fwd_hd512_sm100.py:65`: `-O2` does not reduce spills or time in the cases we checked (same spill counts in three variants, decode times
  within 3%). Reword the comment, or use the default.

## What we checked

**Correctness.** 1,608 random calls with the fixes applied, compared with an fp64 reference: O within 0.5% of the largest output, LSE within 2e-5.
They cover both hd512 kernels and (128, 512) MLA; bf16, fp16, and fp8 for MLA; dense, varlen, `seqused` and paged KV (16, 64, 128); causal; sink; `mask_mod`
with and without aux tensors; head ratios from 1 to 128; empty sequences; fixed and automatic splits. The same calls fail without the fixes
in every affected configuration we reran.

**Static read of the 1CTA kernel**, no problems found:
- all warps derive the same block range and skip the same empty tiles;
- part mbarriers stay in phase with `pipeline_K`, including the Q block that shares it;
- the Q stage is released through `tcgen05.commit`, so K cannot overwrite it before the copy to TMEM finishes;
- every reuse of `sX`, `sRowMax`, `sRowSum` and `sScale` is behind a barrier, as is the new two-phase `sX` in the kb64 kernel;
- TMEM ranges do not overlap, and the first PV of a tile clears O.

**Compile keys.** About 92,000 random hd512 and MLA calls with compilation stubbed out: apart from `num_head_kv` above, no two calls shared a
key while building different kernels.

**Existing kernels.** Apart from findings 1 and 5, they are unaffected.
- The PTX of 228 existing kernels (SM80, SM90, SM100, SM120; forward and backward) is byte-identical before and after the PR, with symbol names
  normalized. The only other kernel compared is the GQA decode of finding 5.
- With the branch merged into `main` (`0ec99dcc`), the same 228 kernels match `main`. Of 255,552 routing configs, 8,011 change, all of them the
  16-bit single-token decode of finding 5.
- On the branch, the MLA and hd512 tests pass from the disk cache with `FLASH_ATTENTION_MLA_1CTA` 0 and 1 (1,532 and 3,244 tests). An earlier
  version, which kept the old route of finding 5, was also tested merged into `main`: the MLA, hd512, decode, combine and config tests passed,
  except `test_splitkv_forwards_explicit_arch`, which also fails on `main` on this machine.

**Performance.** Nothing that needs to change.
- SMEM is 224,256 of 232,448 bytes, so another 64 KB K or V stage does not fit.
- O stores are 256-bit and P stores 128-bit. The scalar `sX` accesses are laid out without bank conflicts. Spills are a few scalars per tile, none
  in the block loops.
- The automatic split count is within 5% of the best fixed count in 9 decode shapes for each of hd512 and (128, 512).

**Not checked:** B200 and VR200 hardware (we only had GB300), and the FlashInfer comparison in the PR description.
