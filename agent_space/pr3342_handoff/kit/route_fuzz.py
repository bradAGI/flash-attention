"""CPU: seeded random selector inputs over every feature flag, for EXISTING shapes only. Same seed => same inputs in both trees."""
import random, json, sys
from flash_attn.cute import config as C
from flash_attn.cute.config import FwdHeuristicInputs as F, MlaFwdHeuristicInputs as M
rng=random.Random(3341); out=[]
def rec(tag,f,fn):
    try: r=repr(fn())
    except Exception as e: r=f"{type(e).__name__}: {str(e)[:160]}"
    out.append((tag,f,r))
ch=rng.choice
def base(hd,hdv,H,Hkv,dt,arch,sms):
    B=ch((1,2,7,32,64,200)); Sq=ch((1,1,1,2,17,128,1000,8192)); Sk=ch((1,63,512,4096,16384,131072))
    vq=ch((False,False,True)); page=ch((None,None,None,16,64,128,256))
    causal=ch((False,True)); local=not causal and ch((False,False,True))
    return dict(device_arch=arch,num_sms=sms,dtype=dt,head_dim=hd,head_dim_v=hdv,num_heads=H,num_heads_kv=Hkv,batch_size=B,total_q=B*Sq,total_k=B*Sk,max_seqlen_q=Sq,max_seqlen_k=Sk,
      has_max_seqlen_q_hint=ch((True,True,False)) if vq else True,causal=causal,local=local,window_size_left=64 if local else None,window_size_right=0 if local else None,
      has_cu_seqlens_q=vq,has_cu_seqlens_k=vq and page is None,has_seqused_k=page is not None or ch((False,False,True)),page_size=page,
      pack_gqa=ch((None,None,True,False)),requested_num_splits=ch((None,None,1,1,4)),disable_2cta=ch((False,False,False,True)),
      has_lse=ch((False,True)),requires_grad=ch((False,False,True)),has_learnable_sink=ch((False,False,False,True)))
ARCH=((80,108),(90,132),(100,148),(103,152),(107,212),(110,160),(120,188),(121,20))
for _ in range(120000):
    a,s=ch(ARCH); hd=ch((8,32,64,96,128,192,256)); hdv=128 if hd==192 else hd; H,Hkv=ch(((8,8),(1,1),(32,4),(6,2),(16,1),(64,8),(12,12)))
    d=base(hd,hdv,H,Hkv,ch(("torch.bfloat16","torch.float16")),a,s)
    d.update(has_mask_mod=ch((False,False,True)),has_score_mod=ch((False,False,True)),use_block_sparsity=ch((False,False,False,True)),requested_use_swapab=ch((None,None,True,False)))
    f=F(**d); rec("std",str(d),lambda: C.select_fwd_config(f)); 
for _ in range(120000):
    a,s=ch(((100,148),(103,152),(107,212))); H,Hkv=ch(((1,1),(3,1),(8,1),(48,1),(64,1),(128,1),(8,2),(16,2),(32,4),(128,2),(64,64)))
    d=base(ch((64,64,512)),512,H,Hkv,ch(("torch.bfloat16","torch.float16","torch.float8_e4m3fn")),a,s)
    if d["local"]: d.update(local=False,window_size_left=None,window_size_right=None)
    x=dict(is_topk_gather=Hkv==1 and ch((False,False,True)),gather_bwd_recompute_p=ch((False,True)),has_descale=ch((False,False,True)),mla_1cta_override=ch((None,None,None,True,False)))
    m=M(fwd=F(**d),**x); rec("mla",str((d,x)),lambda: C.select_mla_fwd_config(m))
json.dump(out,open(sys.argv[1],"w"))
