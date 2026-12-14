"""perf.py hd512|mla128 [reps]: median GPU us per decode call, automatic split count vs fixed ones. L2 is flushed, and the GPU kept busy, before each call."""
import statistics as st, sys, torch
from flash_attn.cute import interface as I
cfg = []; sel = I._get_fwd_config
def spy(*a, **k): r = sel(*a, **k); cfg.append(r[0]); return r
I._get_fwd_config = spy; D = "cuda"; tr = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 21
flush = torch.empty(1 << 30, dtype=torch.uint8, device=D); g = lambda *s: torch.randn(*s, device=D, dtype=torch.bfloat16); print(I.__file__)
def t(f):
    for _ in range(3): f()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for j in range(3): flush.fill_(j)
        a.record(); f(); b.record(); b.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return st.median(ts)
for B, Sk, H, Hk in ((1, 1024, 32, 4), (1, 16384, 32, 4), (4, 8192, 32, 4), (8, 8192, 32, 4), (16, 4096, 32, 4), (32, 1024, 32, 4), (32, 4096, 32, 4), (64, 8192, 32, 4), (8, 4096, 32, 1), (8, 4096, 6, 2)):
    dq = 512 if tr == "hd512" else 128; q, k, v = g(B, 1, H, dq), g(B, Sk, Hk, dq), g(B, Sk, Hk, 512); kw = {} if tr == "hd512" else dict(qv=g(B, 1, H, 512)); res = {}
    for ns in (0, 1, 2, 4, 8, 16, 32):
        res[ns] = t(lambda: I.flash_attn_func(q, k, v, num_splits=ns, **kw))
        if ns == 0: auto = cfg[-1].num_splits
    best = min((x for x in res if x), key=res.get)
    print(f"{tr} B{B} Sk{Sk} {H}/{Hk}: auto={auto} {res[0]:.1f} us | best fixed={best} {res[best]:.1f} us | auto/best {res[0] / res[best]:.2f} | " + " ".join(f"{n}:{x:.1f}" for n, x in res.items()), flush=True)
