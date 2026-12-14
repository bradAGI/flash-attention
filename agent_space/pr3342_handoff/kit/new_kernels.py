"""new_kernels.py <i> <n> <outdir> | list: compile SM120 hd512 / (128,512) MLA variants without a GPU, incl. options the PR tests never use. Saves the cubin built by the compiler bundled with nvidia-cutlass-dsl (the one that ships; do not judge registers or spills with the CUDA toolkit's ptxas)."""
import os, sys, itertools, re, warnings; warnings.filterwarnings("ignore")
os.environ.update(FLASH_ATTENTION_ARCH="sm_120", CUTE_DSL_ARCH="sm_120a", FLASH_ATTENTION_NUM_SMS="188")
C = []
for tr in ("hd512", "mla"):
    for H, Hk in ((32, 4), (16, 1), (8, 8), (6, 2), (32, 1), (128, 2)):
        for lay in ("dense", "cu", "seqused", "paged16", "paged48", "paged64"):
            for sq, ns, causal, sink, pack, dt in ((1, 1, 0, 0, None, "bfloat16"), (1, 4, 0, 1, None, "float16"), (130, 1, 1, 0, None, "bfloat16"), (130, 1, 1, 1, True, "bfloat16"), (130, 3, 1, 1, None, "bfloat16"), (1, 1, 0, 0, False, "bfloat16")):
                C.append((tr, H, Hk, lay, sq, ns, causal, sink, pack, dt))
if sys.argv[1] == "list": print(len(C)); sys.exit()
import torch, cutlass.cute as cute
from torch._subclasses.fake_tensor import FakeTensorMode
from flash_attn.cute import interface as I
i0, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; os.makedirs(out, exist_ok=True)
orig = cute.compile; cur = [None]
def w(*a, **kw):
    kw["options"] = ((kw.get("options") or "") + " --keep-cubin").strip(); f = orig(*a, **kw); t = f.artifacts.CUBIN
    nm = type(a[0]).__name__
    if "512" in nm: open(f"{out}/{cur[0]}__{nm}.cubin", "wb").write(bytes(t))
    return f
cute.compile = w
for idx, c in list(enumerate(C))[i0::n]:
    tr, H, Hk, lay, sq, ns, causal, sink, pack, dt = c; B, sk = 2, 1536; dt = getattr(torch, dt); cur[0] = "_".join(map(str, c))
    with FakeTensorMode():
        g = lambda *s: torch.empty(s, device="cuda", dtype=dt); J = lambda *s: torch.empty(s, device="cuda", dtype=torch.int32)
        pq = lay not in ("dense", "seqused"); Q = (lambda d: g(B * sq, H, d)) if pq else (lambda d: g(B, sq, H, d))
        kw = dict(causal=bool(causal), num_splits=ns, return_lse=True, pack_gqa=pack)
        if lay != "dense": kw.update(max_seqlen_q=sq, max_seqlen_k=sk)
        if pq: kw["cu_seqlens_q"] = J(B + 1)
        K = lambda d: g(B, sk, Hk, d)
        if lay == "cu": K = lambda d: g(B * sk, Hk, d); kw["cu_seqlens_k"] = J(B + 1)
        if lay == "seqused": kw.update(seqused_q=J(B), seqused_k=J(B))
        if lay[:5] == "paged": p = int(lay[5:]); m = sk // p; K = lambda d: g(B * m, p, Hk, d); kw.update(page_table=J(B, m), seqused_k=J(B))
        if sink: kw["learnable_sink"] = torch.empty(H, device="cuda")
        dq = 512 if tr == "hd512" else 128
        if tr == "mla": kw["qv"] = Q(512)
        if lay == "dense": del kw["pack_gqa"]; kw["pack_gqa"] = pack
        try: (I.flash_attn_func if lay == "dense" else I.flash_attn_varlen_func)(Q(dq), K(dq), K(512), **kw); r = "ok"
        except Exception as e: r = f"{type(e).__name__}: {str(e)[:160]}"
    print(f"{cur[0]}: {r}", flush=True)
