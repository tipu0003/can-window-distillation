"""Structural controls. Each teacher is refitted with one route disabled."""
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
from run import OUT,ROOT
import aegis_kd_reference_implementation as a
from meta_run import meta_task

class SmallStudent(a.MicroSSMStudent):
    def __init__(self,input_dim):
        nn.Module.__init__(self)
        m=10; w=12
        self.adapter=nn.Linear(input_dim,m);self.norm0=a.RMSNorm(m)
        self.stem=a.DepthwiseCausalConv(m,5,1);self.block1=a.DiagonalSSMBlock(m,4)
        self.block2=a.DepthwiseCausalConv(m,5,2);self.up=nn.Linear(m,w)
        self.block3=a.DiagonalSSMBlock(w,6)
        self.block4=nn.Sequential(a.RMSNorm(w),nn.Linear(w,w),nn.GELU(),a.RMSNorm(w))
        self.recon=nn.Linear(w,input_dim);self.mu_head=nn.Linear(w,input_dim);self.logvar_head=nn.Linear(w,input_dim)
        self.score_head=nn.Sequential(nn.Linear(w,8),nn.GELU(),nn.Linear(8,1));self.topology_head=nn.Linear(w,64)

def task(spec):
    seed,mode=spec
    if mode in ("small","small_fixed"):
        meta_task((seed,mode),student_type=SmallStudent,constant_weights=(mode=="small_fixed"))
        return
    dest=OUT/f"s{seed}_{mode}";dest.mkdir(exist_ok=True)
    if (dest/"complete.json").exists():return
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(seed)
    with np.load(OUT/"features.npz") as z:
        tr=torch.from_numpy(z["train"]);xx=torch.from_numpy(z["x"])
    meta=pd.read_csv(OUT/"windows.csv")
    rng=np.random.default_rng(seed);cf=tr.clone()
    ix=rng.choice(len(tr),round(.3*len(tr)),replace=False);cf[ix,:,1:]=tr[rng.integers(0,len(tr),size=len(ix)),:,1:]
    teacher=a.GRMSSSMTeacher(9)
    mask=torch.zeros(3);mask[["nolocal","nostate","nograph"].index(mode)]=-1e5
    handle=teacher.router.register_forward_hook(lambda mod,inp,out:out+mask)
    opt=torch.optim.AdamW(teacher.parameters(),lr=.0005,weight_decay=.0001)
    trace=[]
    for epoch in range(10):
        for bi,ids in enumerate(torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed*100+epoch)).split(32)):
            xb=tr[ids];o=teacher(xb); oc=teacher(cf[ids])
            bal=(o["router"].mean((0,1))-1/3).square().sum()
            l=a.masked_reconstruction_loss(o["recon"],xb,.15)+.30*F.smooth_l1_loss(o["next"][:,:-1],xb[:,1:])+.20*a.contrastive_normal_loss(o["h"])+.25*F.relu(.2-oc["score"]+o["score"]).mean()+.05*bal
            opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(teacher.parameters(),1);opt.step()
            trace.append((epoch+1,bi,float(l.detach())))
    pd.DataFrame(trace,columns=["epoch","batch","loss"]).to_csv(dest/"loss.csv",index=False)
    teacher.eval()
    with torch.inference_mode():scores=torch.cat([teacher(t)["score"] for t in xx.split(64)]).numpy()
    tau=float(np.sort(scores[meta.partition=="cal"])[250])
    frame=meta[["id"]].copy();frame["score"]=scores;frame["threshold"]=tau;frame["alert"]=scores>tau
    frame.to_csv(dest/"teacher_scores.csv.gz",index=False,float_format="%.10g")
    torch.save(teacher.state_dict(),dest/"teacher.pt");handle.remove()
    (dest/"complete.json").write_text(json.dumps({"seed":seed,"disabled_route":mode}))
    print("completed",seed,mode,flush=True)
if __name__=="__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(task,[(s,m) for m in ("small","small_fixed","nolocal","nostate","nograph") for s in range(2026,2036)]))
