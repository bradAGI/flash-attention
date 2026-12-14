"""CPU: dump select_mla_fwd_config / select_fwd_config over a grid of EXISTING shapes, for base-vs-PR diff."""
import itertools, json, sys
from flash_attn.cute.config import FwdHeuristicInputs as F, MlaFwdHeuristicInputs as M, select_mla_fwd_config, select_fwd_config
out = {}
def rec(k, fn):
    try: out[k] = repr(fn())
    except Exception as e: out[k] = f"{type(e).__name__}: {str(e)[:120]}"
for arch, sms in ((100,148),(103,152),(107,212)):
  for hd, (H,Hkv), B, Sq, Sk, ns, dt in itertools.product((64,512), ((8,1),(16,1),(64,1),(128,1),(16,2),(32,4),(128,2),(64,64)), (1,4,64,256), (1,2,128), (512,8192,65536), (None,1,4), ("torch.bfloat16","torch.float8_e4m3fn")):
    f = F(device_arch=arch,num_sms=sms,dtype=dt,head_dim=hd,head_dim_v=512,num_heads=H,num_heads_kv=Hkv,batch_size=B,total_q=B*Sq,total_k=B*Sk,max_seqlen_q=Sq,max_seqlen_k=Sk,requested_num_splits=ns)
    rec(f"mla {arch} hd{hd} H{H}/{Hkv} B{B} Sq{Sq} Sk{Sk} ns{ns} {dt}", lambda: select_mla_fwd_config(M(fwd=f)))
for arch, sms in ((80,108),(90,132),(100,148),(103,152),(107,212),(120,188)):
  for hd,(H,Hkv),B,Sq,Sk,ns,vl in itertools.product((32,64,128,256),((8,8),(32,4),(6,2)),(1,64),(1,128,4096),(512,8192),(None,1,4),(False,True)):
    f = F(device_arch=arch,num_sms=sms,dtype="torch.bfloat16",head_dim=hd,head_dim_v=hd,num_heads=H,num_heads_kv=Hkv,batch_size=B,total_q=B*Sq,total_k=B*Sk,max_seqlen_q=Sq,max_seqlen_k=Sk,requested_num_splits=ns,has_cu_seqlens_q=vl,has_cu_seqlens_k=vl)
    rec(f"std {arch} hd{hd} H{H}/{Hkv} B{B} Sq{Sq} Sk{Sk} ns{ns} varlen{vl}", lambda: select_fwd_config(f))
json.dump(out, open(sys.argv[1],"w"), indent=0)
print(len(out), "cases,", sum("Error" in v for v in out.values()), "raised")
