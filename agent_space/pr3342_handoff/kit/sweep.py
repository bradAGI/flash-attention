"""Random O / LSE check of hd512 and (128, 512) MLA forward calls against an fp64 reference.

  sweep.py run [--shard i/n] [--iters 8] [--only SUBSTR] [--repeat 1] [--poison]   needs the GPU under test
  sweep.py selftest                                                                CPU only: checks this script, with planted faults

--poison puts NaN in K and V rows past each sequence's end (inside the allocation). The result must not change.
--repeat N reruns each call and reports any bitwise difference: a race shows up as a nondeterministic result.
Prints one line per configuration and a final "failures N".
"""
import argparse, math, random, sys, warnings
import torch
warnings.filterwarnings("ignore")
P = argparse.ArgumentParser(); P.add_argument("mode", choices=("run", "selftest")); P.add_argument("--shard", default="0/1"); P.add_argument("--iters", type=int, default=8)
P.add_argument("--only", default=""); P.add_argument("--repeat", type=int, default=1); P.add_argument("--poison", action="store_true"); A = P.parse_args()
D = "cuda" if A.mode == "run" else "cpu"; INF = math.inf
i32 = lambda x: torch.tensor(x, device=D, dtype=torch.int32)
cu = lambda l: i32([0] + torch.tensor(l).cumsum(0).tolist())

def ref(q, k, v, qv, scale, causal, sink):
    """One sequence: q (sq, H, d), k / v (sk, Hk, d). Returns O (sq, H, 512) and LSE (H, sq). Rows without keys: O = 0, LSE = sink or -inf."""
    sq, H = q.shape[:2]; sk, Hk = v.shape[:2]; e = lambda x: x.double().repeat_interleave(H // Hk, 1)
    s = torch.einsum("qhd,khd->hqk", q.double(), e(k))
    if qv is not None: s = s + torch.einsum("qhd,khd->hqk", qv.double(), e(v))
    s = s * scale
    if causal: s = s.masked_fill(torch.arange(sk, device=D)[None] > torch.arange(sq, device=D)[:, None] + sk - sq, -INF)
    if sink is not None: s = torch.cat([s, sink.double()[:, None, None].expand(H, sq, 1)], -1)
    if not s.shape[-1]: return torch.zeros(sq, H, v.shape[-1], device=D).double(), torch.full((H, sq), -INF, device=D).double()
    return torch.einsum("hqk,khd->qhd", torch.softmax(s, -1).nan_to_num(0)[..., :sk], e(v)), torch.logsumexp(s, -1)

# ---- call layouts: (q, k, v, qv) are padded (b, s, h, d); lq / lk are the used lengths
def call(api, lay, q, k, v, qv, lq, lk, **kw):
    B, SQ, H = q.shape[:3]; SK = k.shape[1]; cat = lambda x, l: torch.cat([x[b, :n] for b, n in enumerate(l)]); mla = qv is not None
    if lay == "dense": O, L = api.flash_attn_func(q, k, v, return_lse=True, **(dict(qv=qv) if mla else {}), **kw)
    else:
        kw.update(max_seqlen_q=max(lq), max_seqlen_k=SK)
        if lay == "seqused": qq, qvv = q, qv; kw.update(seqused_q=i32(lq), seqused_k=i32(lk))
        else: qq, qvv = cat(q, lq), cat(qv, lq) if mla else None; kw["cu_seqlens_q"] = cu(lq)
        if lay == "cu": k, v = cat(k, lk), cat(v, lk); kw["cu_seqlens_k"] = cu(lk)
        if lay == "cuq_usedk": kw["seqused_k"] = i32(lk)
        if lay[0] == "p":
            p = int(lay[1:]); m = SK // p; perm = torch.randperm(B * m, device=D); pool = lambda x: torch.empty_like(x).reshape(B * m, p, *x.shape[2:]).index_copy_(0, perm, x.reshape(B * m, p, *x.shape[2:]))
            k, v = pool(k), pool(v); kw.update(page_table=perm.int().reshape(B, m), seqused_k=i32(lk))
        if mla: kw["qv"] = qvv
        O, L = api.flash_attn_varlen_func(qq, k, v, return_lse=True, **kw)
    if O.ndim == 4: return [(O[b, :n], L[b, :n].T if mla else L[b, :, :n]) for b, n in enumerate(lq)]
    c = cu(lq).tolist(); return [(O[c[b]:c[b + 1]], L[c[b]:c[b + 1]].T if mla else L[:, c[b]:c[b + 1]]) for b in range(B)]

class Stub:
    """CPU stand-in with the API's layouts, built on ref(). fault: None, 'drop_keys', 'lse', 'overrun', 'unused'."""
    fault = None
    def flash_attn_func(s, q, k, v, qv=None, **kw): B = q.shape[0]; return s.go([q[b] for b in range(B)], [k[b] for b in range(B)], [v[b] for b in range(B)], None if qv is None else [qv[b] for b in range(B)], None, **kw)
    def flash_attn_varlen_func(s, q, k, v, qv=None, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None, page_table=None, max_seqlen_q=None, max_seqlen_k=None, **kw):
        if cu_seqlens_q is not None: c = cu_seqlens_q.tolist(); sp = lambda x: [x[a:b] for a, b in zip(c, c[1:])]
        else: c = None; sp = lambda x: [x[b, :n] for b, n in enumerate(seqused_q.tolist())]
        qs, qvs = sp(q), None if qv is None else sp(qv); B = len(qs)
        if cu_seqlens_k is not None: d = cu_seqlens_k.tolist(); ks, vs = [[x[a:b] for a, b in zip(d, d[1:])] for x in (k, v)]
        else:
            if page_table is not None: k, v = [x[page_table.long()].flatten(1, 2) for x in (k, v)]
            ks, vs = [[x[b, :n + (8 if s.fault == "unused" else 0)] for b, n in enumerate(seqused_k.tolist())] for x in (k, v)]
        return s.go(qs, ks, vs, qvs, q.shape[1] if c is None else 0, **kw)
    def go(s, qs, ks, vs, qvs, pad, softmax_scale=None, causal=False, learnable_sink=None, **kw):
        if s.fault == "drop_keys": ks, vs = [[x[: max(len(x) - 1, 0)] for x in y] for y in (ks, vs)]
        r = [ref(q, k, v, qvs[b] if qvs else None, softmax_scale, causal, learnable_sink) for b, (q, k, v) in enumerate(zip(qs, ks, vs))]
        O, L = [x[0].float() for x in r], [x[1].float() + (.01 if s.fault == "lse" else 0) for x in r]
        if s.fault == "overrun":
            for a in O[1:]: a[0] = 0.
        if pad != 0: n = max(len(o) for o in O) if pad is None else pad; f = torch.nn.functional.pad; O = torch.stack([f(o, (0, 0, 0, 0, 0, n - len(o))) for o in O]); L = torch.stack([f(l, (0, n - l.shape[1])) for l in L]); return O, L.transpose(1, 2) if qvs else L
        return torch.cat(O), torch.cat(L, 1).T if qvs else torch.cat(L, 1)

HEADS = [(32, 4), (16, 2), (8, 8), (6, 2), (16, 1), (32, 1), (64, 1), (5, 5), (12, 4), (128, 2)]; LAY = ["dense", "cu", "seqused", "cuq_usedk", "p16", "p32", "p48", "p64"]
R = random.Random(11); CFG = []
for tr in ("hd512", "mla128"):
    for lay in LAY:
        for sq, ns in (("one", 1), ("one", 0), ("one", "split"), ("short", 1), ("long", 1), ("long", "split")):
            H, Hk = R.choice(HEADS); pack = None if R.random() < .5 else R.choice([True, False]); lo, hi = (16, 64)
            if pack and (H == Hk or any(t % (H // Hk) for t in (lo, hi))): pack = None   # the selector rejects ratios that do not divide the tile
            CFG.append((tr, R.choice(["bfloat16", "bfloat16", "float16"]), H, Hk, lay, sq, ns, pack, R.random() < .5, R.random() < .35))
for H, Hk, lay, dt, causal, sink in ((32, 4, "dense", "bfloat16", 1, 0), (16, 2, "seqused", "float16", 0, 1), (16, 1, "cuq_usedk", "bfloat16", 1, 1), (16, 2, "p64", "bfloat16", 0, 0), (8, 4, "p48", "bfloat16", 1, 0), (32, 4, "dense", "float16", 0, 1)):
    CFG.append(("hd512", dt, H, Hk, lay, "long", 1, True, bool(causal), bool(sink)))   # packed prefill: not covered by the PR's tests
name = lambda c: "{} {} {}/{} {} q={} ns={} pack={} causal={} sink={}".format(*c[:8], int(c[8]), int(c[9]))

def one(api, c, seed, bound_o=.02, bound_l=1e-3):
    """Returns (problem or None, O error, LSE error, kernel)."""
    tr, dt, H, Hk, lay, sq, ns, pack, causal, use_sink = c; r = random.Random(seed); torch.manual_seed(seed); dt = getattr(torch, dt)
    B = r.randint(2, 6); hi = {"one": 1, "short": r.choice((2, 15, 17, 40)), "long": r.choice((63, 65, 130, 257))}[sq]; K = r.choice((1, 31, 32, 33, 64, 129, 400, 1025))
    if D == 'cpu': K, hi = min(K, 65), min(hi, 33)   # the selftest only has to exercise the script
    if lay[0] == "p": K = -(-K // int(lay[1:])) * int(lay[1:])
    lq = [hi] * B if lay == "dense" else [r.randint(1, hi) for _ in range(B)]; lq[-1] = hi
    lk = [K] * B if lay == "dense" else [r.choice((0, K, r.randint(0, K), r.randint(0, K))) for _ in range(B)]; lk[-1] = K
    dq = 512 if tr == "hd512" else 128; g = lambda *s: torch.randn(*s, device=D); q, k, v = g(B, hi, H, dq), g(B, K, Hk, dq), g(B, K, Hk, 512); qv = g(B, hi, H, 512) if tr != "hd512" else None
    for b in range(B):       # peaked logits: a missing or misplaced key changes O visibly. Half the rows aim at the last keys.
        for h in range(H):
            n = max(lk[b], 1); t = torch.randint(0, n, (hi,), device=D); t[::2] = n - 1; q[b, :, h] = .4 * k[b, t, h * Hk // H] + .5 * q[b, :, h]
            if qv is not None: qv[b, :, h] = .4 * v[b, t, h * Hk // H] + .5 * qv[b, :, h]
    q, k, v = q.to(dt), k.to(dt), v.to(dt); qv = None if qv is None else qv.to(dt); sink = g(H) * 2 if use_sink else None; scale = (dq + (512 if qv is not None else 0)) ** -.5
    rf = [ref(q[b, :lq[b]], k[b, :lk[b]], v[b, :lk[b]], None if qv is None else qv[b, :lq[b]], scale, causal, sink) for b in range(B)]
    if A.poison and lay not in ("dense", "cu"):
        for b, n in enumerate(lk): k[b, n:] = math.nan; v[b, n:] = math.nan
    kw = dict(softmax_scale=scale, causal=causal, num_splits=r.choice((2, 3, 7)) if ns == "split" else ns, pack_gqa=pack)
    if sink is not None: kw["learnable_sink"] = sink
    pstate = torch.get_rng_state(); res = call(api, lay, q, k, v, qv, lq, lk, **kw)
    for _ in range(A.repeat - 1):
        torch.set_rng_state(pstate); again = call(api, lay, q, k, v, qv, lq, lk, **kw)
        if any(not torch.equal(a, x, ) or not torch.equal(l, y) for (a, l), (x, y) in zip(res, again)): return f"NONDETERMINISTIC seed {seed}", 0., 0.
    eo = el = 0.; bad = None
    for b, ((o, l), (ro, rl)) in enumerate(zip(res, rf)):
        if not ro.numel(): continue
        if o.isnan().any() or l.isnan().any(): bad = f"NaN seed {seed} seq {b}"; continue
        eo = max(eo, ((o.double() - ro).abs().max() / ro.abs().max().clamp_min(1e-2)).item())
        if not torch.equal(l.isinf(), rl.isinf()): bad = f"LSE inf pattern seed {seed} seq {b}"; continue
        m = ~rl.isinf(); el = max(el, (l.double() - rl)[m].abs().max().item() if m.any() else 0.)
        if (eo > bound_o or el > bound_l) and not bad: bad = f"error seed {seed} seq {b} B={B} lq={lq} lk={lk} O {eo:.3g} LSE {el:.3g}"
    return bad, eo, el

if A.mode == "selftest":
    s = Stub(); n = sum(one(s, c, 1000 * i + t)[0] is not None for i, c in enumerate(CFG) for t in range(2)); print("no fault: failures", n, "of", 2 * len(CFG)); ok = n == 0
    for f in ("drop_keys", "lse", "overrun", "unused"):
        s.fault = f; A.poison = f == "unused"; cs = [(i, c) for i, c in enumerate(CFG) if f != "unused" or c[4] not in ("dense", "cu")]
        hit = sum(any(one(s, c, 1000 * i + t)[0] for t in range(3)) for i, c in cs); print(f"planted {f}: caught in {hit} of {len(cs)} configurations"); ok &= hit > .8 * len(cs)
    print("selftest", "ok" if ok else "FAILED"); sys.exit(not ok)
from flash_attn.cute import interface as I
print("testing", I.__file__); seen = []; sel = I._get_fwd_config
def spy(*a, **k): r = sel(*a, **k); seen.append(r[0]); return r
I._get_fwd_config = spy; sh, n = map(int, A.shard.split("/")); fails = 0
for i, c in enumerate(CFG):
    if i % n != sh or A.only not in name(c): continue
    out, kern = [], set()
    for t in range(A.iters):
        seen.clear()
        try: out.append(one(I, c, 1000 * i + t))
        except Exception as e: out.append((f"{type(e).__name__} seed {1000 * i + t}: {str(e)[:150]}", 0., 0.))
        if seen: kern.add((seen[-1].tile_m, seen[-1].num_splits))
    bad = [x[0] for x in out if x[0]]; fails += len(bad); print(f"#{i:02d} {name(c)} | (tile_m, splits) {sorted(kern)[:4]} | O {max(x[1] for x in out):.4f} LSE {max(x[2] for x in out):.1e} | {'ok' if not bad else f'FAIL {len(bad)}/{len(out)}: {bad[0]}'}", flush=True)
print("failures", fails)
