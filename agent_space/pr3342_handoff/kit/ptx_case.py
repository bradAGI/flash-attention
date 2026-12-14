"""ptx_case.py <case> <outdir>: compile ONE call (fwd, or fwd+bwd) under fake tensors in a fresh process; save normalised PTX of every kernel."""
import os,sys,re
CASES={}
def case(n,arch=None,**env):
    def d(f): CASES[n]=(f,arch,env); return f
    return d
def lay(fn,v,**k): return k
E=dict
std=lambda **k: ("std",k); mla=lambda **k: ("mla",k)
T={}
for hd in (64,128,256):
    for c in (0,1):
        T[f"std_hd{hd}_c{c}"]=std(hd=hd,causal=c); T[f"std_hd{hd}_c{c}_bwd"]=std(hd=hd,causal=c,grad=1)
    for x in ("varlen","paged128","paged16"): T[f"std_hd{hd}_{x}"]=std(hd=hd,layout=x)
    T[f"std_hd{hd}_varlen_bwd"]=std(hd=hd,layout="varlen",grad=1,causal=1)
    T[f"std_hd{hd}_decode"]=std(hd=hd,sq=1,sk=4096,H=32,Hk=4); T[f"std_hd{hd}_decode_split"]=std(hd=hd,sq=1,sk=4096,H=32,Hk=4,ns=4); T[f"std_hd{hd}_decode_std_split"]=std(hd=hd,sq=1,sk=4096,H=32,Hk=4,ns=4,env=E(FLASH_ATTENTION_SM100_BACKEND="standard"))
    T[f"std_hd{hd}_sink"]=std(hd=hd,sink=1,causal=1); T[f"std_hd{hd}_local"]=std(hd=hd,window=(64,0)); T[f"std_hd{hd}_gqa_bwd"]=std(hd=hd,H=32,Hk=4,grad=1,causal=1)
for k in ("0","1"):
    e=E(FLASH_ATTENTION_MLA_1CTA=k)
    for H in (12,16,64,128):
        for c in (0,1): T[f"mla{k}_H{H}_c{c}"]=mla(H=H,causal=c,env=e)
        T[f"mla{k}_H{H}_decode"]=mla(H=H,sq=1,sk=2048,env=e); T[f"mla{k}_H{H}_varlen"]=mla(H=H,layout="varlen",causal=1,env=e)
        for p in (16,64,128): T[f"mla{k}_H{H}_paged{p}"]=mla(H=H,layout=f"paged{p}",env=e)
        T[f"mla{k}_H{H}_norope"]=mla(H=H,rope=0,env=e); T[f"mla{k}_H{H}_sink"]=mla(H=H,sink=1,env=e)
    T[f"mla{k}_gqa16_2"]=mla(H=16,Hk=2,env=e); T[f"mla{k}_gqa16_2_decode"]=mla(H=16,Hk=2,sq=1,sk=2048,env=e)
    for H in (12,64,128):
        T[f"mla{k}_H{H}_sparse"]=mla(H=H,topk=128,sk=1024,env=e); T[f"mla{k}_H{H}_sparse_bwd"]=mla(H=H,topk=128,sk=1024,grad=1,env=e)
for H in (12,64): T[f"mla1_H{H}_split"]=mla(H=H,sq=1,sk=4096,ns=4,env=E(FLASH_ATTENTION_MLA_1CTA="1")); T[f"mla1_H{H}_fp8"]=mla(H=H,fp8=1,env=E(FLASH_ATTENTION_MLA_1CTA="1"))
for a in ("80","90","120"):
    for x in (dict(),dict(causal=1,H=32,Hk=4),dict(layout="varlen")): T[f"sm{a}_{'_'.join(map(str,x.values())) or 'dense'}"]=std(hd=128,**x,arch=a)
    if a!="80": T[f"sm{a}_bwd"]=std(hd=128,grad=1,causal=1,arch=a); T[f"sm{a}_varlen_bwd"]=std(hd=64,grad=1,layout="varlen",arch=a)
# more existing SM120 kernels: every head dim, varlen / paged / packed GQA / sink, and backward
for hd in (32,64,96,128,256):
    for n,x in dict(c0={},c1=dict(causal=1),gqa=dict(causal=1,H=32,Hk=4),varlen=dict(layout="varlen",causal=1),paged64=dict(layout="paged64"),decode=dict(sq=1,sk=4096,H=32,Hk=4),sink=dict(sink=1,causal=1),window=dict(window=(64,0))).items(): T[f"sm120_hd{hd}_{n}"]=std(hd=hd,arch="120",**x)
if sys.argv[1]=="list": print("\n".join(T)); sys.exit()
kind,k=T[sys.argv[1]]; os.environ.update(k.pop("env",{})); a=k.pop("arch","103")  # fixed arch: the matrix must not depend on the machine
if a: os.environ["FLASH_ATTENTION_NUM_SMS"]={"80":"108","90":"132","103":"152","120":"188"}[a]
if a: os.environ.update(FLASH_ATTENTION_ARCH=f"sm_{a}",CUTE_DSL_ARCH=f"sm_{a}"+("a" if a!="80" else ""))
import torch,cutlass.cute as cute
from torch._subclasses.fake_tensor import FakeTensorMode
orig=cute.compile; i=[0]; out=f"{sys.argv[2]}/{sys.argv[1]}"; os.makedirs(out,exist_ok=True)
def norm(t):
    n={}
    def r(m): b=re.sub(r"_param_\d+$","",m.group(0)); return f"K{n.setdefault(b,len(n))}{m.group(0)[len(b):]}"
    return re.sub(r"kernel_cutlass_kernel_\w+",r,t)
def w(*a,**kw):
    kw["options"]=((kw.get("options") or "")+" --keep-ptx").strip(); f=orig(*a,**kw); t=f.artifacts.PTX
    open(f"{out}/{i[0]:02d}_{type(a[0]).__name__}.ptx","w").write(norm(t if isinstance(t,str) else bytes(t).decode())); i[0]+=1; return f
cute.compile=w
from flash_attn.cute.interface import flash_attn_func,flash_attn_varlen_func,_flash_attn_fwd
def go(hd=64,H=16,Hk=None,sq=128,sk=256,causal=0,layout="dense",ns=1,sink=0,window=None,grad=0,rope=1,topk=0,fp8=0):
    Hk=Hk or (1 if kind=="mla" else H); B=2; dt=torch.float8_e4m3fn if fp8 else torch.bfloat16; dv=512 if kind=="mla" else hd
    kw=dict(causal=bool(causal),num_splits=ns)
    with FakeTensorMode():
        g=lambda *s: torch.empty(s,device="cuda",dtype=dt,requires_grad=bool(grad)); I=lambda *s: torch.empty(s,device="cuda",dtype=torch.int32)
        vl=layout!="dense"; Q=(lambda d: g(B*sq,H,d)) if vl else (lambda d: g(B,sq,H,d)); n=0
        if layout.startswith("paged"): p=int(layout[5:]); n=sk//p; K=lambda d: g(B*n,p,Hk,d); kw.update(page_table=I(B,n),seqused_k=I(B))
        elif vl: K=lambda d: g(B*sk,Hk,d); kw.update(cu_seqlens_k=I(B+1))
        else: K=lambda d: g(B,sk,Hk,d)
        if vl: kw.update(cu_seqlens_q=I(B+1),max_seqlen_q=sq,max_seqlen_k=sk)
        q,kk,v=Q(hd),K(hd),K(dv)
        if kind=="mla":
            kw["qv"]=Q(dv)
            if not rope: q=kk=None
        if sink: kw["learnable_sink"]=torch.empty(H,device="cuda")
        if window: kw["window_size"]=window
        if topk: kw["gather_kv_indices"]=I(B,sq,topk)
        o=(flash_attn_varlen_func if vl else flash_attn_func)(q,kk,v,**kw)[0]
        if grad: o.sum().backward()
go(**k)
