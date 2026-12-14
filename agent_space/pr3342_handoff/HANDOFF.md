# Handoff: review of flash-attention PR 3342 (SM120 head_dim 512)

For the agent on the RTX PRO 6000 machine (SM120). Written 2026-12-14 on a GB300 machine that reviewed the companion PR 3341.
Nothing here ran on an SM120 GPU. Items marked **read** come from reading the source, **compiled** from building kernels without a GPU.

## Task

Review PR 3342 of `Dao-AILab/flash-attention` for Jay Shah, a maintainer.

- Head reviewed here: `757bd644`, two commits on `main` at `a05e3822` (the merge of PR 3341). Check for a newer head first.
- Author: `lucianommartins`.
- This branch, `review/pr3342-handoff`, is the PR head plus one commit that adds `agent_space/pr3342_handoff/`. **Do not build fixes on it.** Cut the
  fix branch from the PR head, so that commit never reaches the author's branch. Delete this branch when the review is done.
- The branch is public. Treat everything here as readable by the author, and the race below as unconfirmed until it is reproduced.
- No review has been posted on 3342.

Jay's priorities, in order (stated for 3341; confirm they carry over):
1. Correctness of the new kernels: static reading plus coverage.
2. Minimal change to shared helpers and the host interface.
3. No regressions to existing kernels, ideally byte-identical.
4. Performance: only obvious, easily fixed problems. No deep rewriting.

Suggested deliverables, as for 3341: a review file in `agent_space/`, and a branch with one fix or test commit per topic for the author to
cherry-pick. **Ask Jay before pushing, posting, approving or merging.** Approval for one action does not cover the next.

## What the PR adds

SM120 has no TMEM, `tcgen05` or TMA use here: the kernels use `mma.sync`, register accumulators and `cp.async`, with a 99 KB SMEM limit. Most
of the 3341 risk areas (descriptors, mbarrier pipelines, TMEM) do not exist here.

| Call | Class in `flash_fwd_hd512_sm120.py` | Tile, warps | Selected when |
|---|---|---|---|
| hd512 prefill | `FlashAttentionForwardHd512Sm120` (line 45) | 64 x 32, 8 warps (4 in M x 2) | otherwise |
| hd512 decode, split-KV | `FlashAttentionDecodeHd512Sm120`, `has_qv=False` (line 790) | 16 x 32, 4 warps | `num_splits > 1`, one query token, or packed Q rows <= 16 |
| (128, 512) MLA with `qv` | same class, `has_qv=True` | 16 x 32, 4 warps | always, any `seqlen_q` |

Split-KV on SM120 is new: until this PR the SM120 forward rejected `num_splits > 1`, so the combine kernel had no SM120 forward caller.

## Start here: a likely race in the prefill kernel (read, not reproduced)

`flash_fwd_hd512_sm120.py`, per-block softmax of the prefill kernel:

```
550  sRed[row0, warp_nd] = lm0        # this warp's row max
552  barrier()
553  gm0 = max(sRed[row0, 0], sRed[row0, 1])   # both warps read both slots
605  sRed[row0, warp_nd] = ls0        # row sum, SAME slots, no barrier since the read
607  barrier()
608  row_sum_0 += sRed[row0, 0] + sRed[row0, 1]
```

The two warps that share rows (`warp_nd` 0 and 1) each read the other's slot. If one is held up after the barrier at 552, the other can
already have overwritten its max with its sum. The two warps then use different row maxima, and O or LSE is silently wrong. The window is
long (O rescale and `exp2`), so ordinary tests will probably pass. The decode kernel is not affected: it uses columns 0-3 for max and 4-7 for
sum. The prefill layout already allocates 4 columns and uses only 2, so this looks like an oversight.

To settle it, follow `AI/DEBUG_METHODOLOGY.md`. `kit/race_delay.patch` holds `warp_nd == 1` for 100 us between the barrier and its read.
`kit/race_fix.patch` puts the sums in columns 2-3. Both were compiled together, but never run.

| Tree | Prediction if the race is real |
|---|---|
| PR | passes, or rarely differs between runs |
| PR + delay | wrong O or LSE in prefill, reliably |
| PR + delay + fix | correct |

If PR + delay is still correct, the analysis is wrong: drop the finding. `compute-sanitizer --tool=racecheck` is a useful second
opinion, since there is no TMA here to cause its known false positives.

## Already checked (compiled, or host code only)

| Check | Result |
|---|---|
| Routing, `main` vs PR, 255,552 existing-shape configs | 0 changed |
| PTX of existing kernels, `main` vs PR | 177 of 177 identical: SM80, SM90, SM100 and SM120 forward, MLA |
| Same matrix, not comparable without a GPU | 34 cases: 22 backward, 12 standard SM100 forward. Run these on the new machine |
| New kernels over 432 option combinations | 420 compile; 12 give a clean `ValueError` (`pack_gqa=True` with a ratio that does not divide the tile) |
| Registers and spills of those 420 | No `LDL`/`STL` in any. Highest register R250 in decode, R239 in prefill, so there is little headroom |

`mask_mod` was not in that matrix: check that it does not spill, especially in prefill.

## Leads to check

**Coverage gaps in `test_flash_attn_hd512_sm120.py`** (read). The hd512 tests carry over most lessons from 3341. The MLA
coverage is much thinner.
1. The (128, 512) MLA path has one real test (line 197): paged with 64-key pages, one token, ratio 8, no causal. It compares against the PR's
   own hd512 path, not an independent reference. Untested: dense, varlen, `seqused`, causal, several query tokens, sink, other head
   ratios, unused V rows, loading from the disk cache.
2. `pack_gqa` is never passed. Prefill defaults to unpacked (`config.py:1919`), so packed prefill never runs. The docstring at line 350
   claims "packed and unpacked".
3. `mask_mod` tests do not check LSE, do not cover split-KV, and do not assert which kernel ran.
4. Paged KV tests use flat random logits with an absolute bound of 0.02. On 3341 such tests passed with the last 64 keys dropped.
5. Head ratios above 16 and page size 48 are not tested.

**Behaviour** (read)
6. `validate_fwd_config` and `validate_mla_fwd_config` return early for these shapes, so an explicit config with an unsupported `pack_gqa`, or an
   MLA config with another `kernel`, is not rejected. For MLA, `pack_gqa=True` with an unpackable ratio is silently ignored; hd512 raises.
7. `seqlen_k_per_split` is silently ignored. The SM100 hd512 path merged with 3341 also returns before that check.
8. Check the MLA LSE layout through the combine: the SM120 kernel takes the partials as (splits, b, h, s), unlike the other MLA kernels
   (`interface.py:1023` and `1409`), and returns (b, s, h).

**Performance** (read; only worth raising if measurements agree)
9. Decode with more than 16 query heads per KV head is not packed (`config.py:1907`), so every query head loads KV itself, with 1 of 16 rows
   used. For example 32/1 and 64/2.
10. Prefill is unpacked by default. Compare with `pack_gqa=True`.
11. Split-KV stores the fp32 partials one element at a time (lines 746 and 1650). Wider stores may be an easy win.
12. Compare automatic split counts with fixed ones (`kit/perf.py`).

Claims from the author to verify, not assume: 423 config tests and 75 SM120 tests pass; SMEM of 84.5, 81.5 and 61.5 KB; the benchmark tables.

**Related:** PR 3109 (open, `lucifer1004`) moves SM120 forward and backward into `flash_attn/cute/sm120/` and changes `config.py`, `interface.py` and the
combine kernel. Ask Jay which should land first.

## Decisions already made (do not reopen)

- Forward only. Backward, fp8, sliding window and softcap at head_dim 512 are out of scope.
- hd512 follows the standard kernels: with varlen KV, unused V rows must not affect the output. For paged KV, the documented contract is
  that rows in a partly used page must be finite. (The SM120 loads skip unused rows, so they should be immune in both cases.)
- The `requires_grad` check also rejects calls under `torch.no_grad()`. This matches the FP8 check; a fix is a separate PR. Do not raise it here.
- The auto-split rule that slows short-context MLA decode on SM100 is also a separate PR.
- The hd512 kernels ignore a caller's `scheduler_metadata`.

## Setup

```bash
git clone https://github.com/Dao-AILab/flash-attention && cd flash-attention
git switch review/pr3342-handoff                       # PR head + this directory
git fetch origin pull/3342/head:pr3342                 # compare with 757bd644: the PR may have moved
git worktree add agent_space/pr3342 pr3342             # review and fix here
git worktree add --detach agent_space/main_ref a05e3822  # regression baseline
python -m venv .venv && .venv/bin/pip install -e "flash_attn/cute[dev]" nvidia-cuda-nvdisasm
export KIT=$PWD/agent_space/pr3342_handoff/kit PY=$PWD/.venv/bin/python
```

Versions used here: Python 3.11, `nvidia-cutlass-dsl` 4.8.1, `quack-kernels` 0.6.5, torch 2.13.0+cu130, `apache-tvm-ffi` 0.1.13.post0,
`nvidia-cuda-nvdisasm` 13.3.73, driver 580.159.03. `flash_attn` needs only the `cute` part: skip FlashAttention-2 (`flash_attn_2_cuda`).

**Make sure you test the right tree.** The editable install points `flash_attn.cute` at the main checkout, even from inside a worktree. In each worktree:

```bash
mkdir -p agent_space/pypath/flash_attn && ln -s "$PWD/flash_attn/cute" agent_space/pypath/flash_attn/cute
export PYTHONPATH=$PWD/agent_space/pypath      # then run from the worktree root
```

Print `flash_attn.cute.interface.__file__` before trusting any result. Run script files: `python -c` picks up the old top-level package.

**Other traps that cost time on 3341**
- `ptxas` is bundled with `nvidia-cutlass-dsl`. Never judge registers, spills or code from the CUDA toolkit's `ptxas`. Inspect the cubin instead
  (`--keep-cubin`, then `nvdisasm`); `kit/new_kernels.py` and `kit/cubin_stats.py` do this.
- Kept PTX and cubin files have truncated names that collide. Parallel builds sharing a directory overwrite each other and look like compiler
  non-determinism. Give each process its own `CUTE_DSL_DUMP_DIR`.
- Compile-only runs cannot see call-time bugs. On 3341 a missing argument broke every call that loaded its kernel from the disk cache.
- `tests/cute/conftest.py` sets `FLASH_ATTENTION_MLA_1CTA=0`. The SM120 MLA selection returns before reading it, so it should not matter here.
- At the selector, automatic split-KV is `requested_num_splits=None`. `num_splits=0` is only the interface spelling.
- MLA (`qv`) returns LSE as (b, s, h); the standard API returns (b, h, s).
- Run one memory-heavy job per GPU; out-of-memory errors are easy to mistake for bugs.
- CUDA timing events on GB300 step in about 2 us. Do not read much into differences on calls below 30 us.

## Kit

Run from the root of the worktree under test with `PYTHONPATH` set, for example `$PY $KIT/sweep.py run`. Apply patches with `git apply $KIT/race_delay.patch`.

| Script | Use | State |
|---|---|---|
| `kit/sweep.py run --shard 0/1 --iters 8` | Random O and LSE check against an fp64 reference: both tracks, 8 layouts, head ratios 1 to 64, packed or not, causal, sink, split-KV | Self-test passes on CPU and catches 4 kinds of planted fault. Never run against a real kernel |
| `kit/sweep.py run --poison` | NaN in unused K and V rows; results must not change | same |
| `kit/sweep.py run --repeat 20 --only "q=long ns=1"` | Reruns each call and compares bit by bit (for the race). The `hd512` lines use the prefill kernel; the `mla128` lines use the decode kernel and act as a control | same |
| `kit/new_kernels.py i n OUTDIR`, `kit/cubin_stats.py OUTDIR NVDISASM` | Build the new kernels, count spills. No GPU needed | Run here |
| `kit/ptx_matrix.sh TREE OUTDIR JOBS`, `kit/ptx_compare.py A B` | Existing-kernel byte identity. The script hides the GPU; remove `CUDA_VISIBLE_DEVICES=""` in it to cover the other 34 cases | Run here |
| `kit/route_snapshot.py OUT.json`, `kit/route_fuzz.py OUT.json` | Selector output for existing shapes; run in both trees and diff | Run here |
| `kit/perf.py hd512` or `mla128` | Decode time, automatic vs fixed splits | Never run |
| `kit/race_delay.patch`, `kit/race_fix.patch` | See the race above; use with `git apply` | Compiled, never run |

`kit/sweep.py selftest` takes about 6 minutes on CPU. If the sweep reports failures, first suspect the script and confirm one case by hand. `reference/` has the two reviews posted on 3341, for format and tone.

## Suggested order

1. Confirm the PR head, the environment and the imported tree. Run the PR's own SM120 tests once, plus the two config test files.
2. Settle the race.
3. Run the sweep, then with `--poison`. Add the missing MLA and packed-prefill tests.
4. Read the decode kernel and the interface branches against the leads above.
5. Finish the 34 byte-identity cases. Run the existing SM120 tests only as far as the shared changes require.
6. Time decode splits and packed prefill.
7. Write the review. Say what was not checked: SM121 (DGX Spark) has a different SM count, and the FlashInfer and Triton comparisons need those libraries.

Author-facing text must not mention local paths, private forks or anyone's email. Commit messages and PR text follow the attribution settings of that machine's session.
