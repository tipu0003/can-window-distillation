"""Per-window transfer weights and a differentiable one-step update of the input adapter."""
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import functional_call
from concurrent.futures import ProcessPoolExecutor
import aegis_kd_reference_implementation as a
from run import OUT, ROOT, TERMS

def window_self(o,x,mask):
    recon=F.smooth_l1_loss(o["recon"],x,reduction="none").mean(-1)
    nll=.5*((x-o["mu"]).square()*torch.exp(-o["logvar"])+o["logvar"]).mean((1,2))
    return (recon*mask).sum(1)/mask.sum(1).clamp_min(1)+.15*nll

def components(to,so,co):
    tp=to["token_score"].softmax(-1)
    score=F.kl_div(so["token_score"].log_softmax(-1),tp,reduction="none").sum(-1)
    ht=F.normalize(to["h"],dim=-1)[...,:so["h"].shape[-1]]
    hs=F.normalize(so["h"],dim=-1)
    cost=torch.cdist(ht,hs).square()
    plan=a.sinkhorn_transport(cost,.05,20)
    ot=(cost*plan).sum((1,2))
    graph=(so["adj"]-to["adj"]).square().mean((1,2))
    unc=(so["mu"]-to["mu"]).abs().mean((1,2))+(so["logvar"]-to["logvar"]).abs().mean((1,2))
    rank=F.relu(.2-co["score"]+so["score"])
    return torch.stack([score,ot,graph,unc,rank],dim=1)

def meta_inputs():
    features=["ID"]+[f"DATA_{i}" for i in range(8)]
    import json
    pp=json.loads((OUT/"preprocess.json").read_text())
    train=pd.read_csv(OUT/"training_windows.csv").train_row.to_numpy()
    avail=np.setdiff1d(np.arange(0,pp["boundaries"][0]-63,64),train)
    rng=np.random.default_rng(50811)
    starts=np.sort(rng.choice(avail,64,replace=False))
    raw=pd.read_csv(ROOT/"data"/"decimal_benign.csv",usecols=features,nrows=int(starts[-1]+64))[features].to_numpy()
    arr=raw[starts[:,None]+np.arange(64)]
    return starts,torch.tensor(np.clip((arr-np.array(pp["median"]))/np.array(pp["scale"]),-8,8),dtype=torch.float32)

def meta_task(spec, student_type=None, constant_weights=False):
    seed,mode=spec
    dest=OUT/f"s{seed}_{mode}"
    dest.mkdir(exist_ok=True)
    if (dest/"complete.json").exists(): return
    torch.set_num_threads(1);torch.manual_seed(seed+10000);torch.use_deterministic_algorithms(True)
    with np.load(OUT/"features.npz") as z: tr=torch.from_numpy(z["train"]); xx=torch.from_numpy(z["x"])
    meta=pd.read_csv(OUT/"windows.csv")
    mstarts,mx=meta_inputs()
    pd.DataFrame({"meta_row":mstarts}).to_csv(dest/"meta_windows.csv",index=False)
    rng=np.random.default_rng(seed);cf=tr.clone();ii=rng.choice(len(tr),round(.3*len(tr)),replace=False)
    cf[ii,:,1:]=tr[rng.integers(0,len(tr),size=len(ii)),:,1:]
    teacher=a.GRMSSSMTeacher(9)
    teacher.load_state_dict(torch.load(OUT/f"teacher_{seed}{'_nocf' if mode=='meta_nocf' else ''}.pt",weights_only=True))
    teacher.eval()
    torch.manual_seed(seed+10000); student=(student_type or a.MicroSSMStudent)(9); ctl=a.MARDC()
    so=torch.optim.AdamW(student.parameters(),lr=.0003,weight_decay=.0001)
    co=torch.optim.AdamW(ctl.parameters(),lr=.0001,weight_decay=.00001)
    enabled=torch.tensor([mode!="meta_drop_"+t and not(mode=="meta_nocf" and t=="rank") for t in TERMS],dtype=torch.float32)
    active=enabled.bool()
    trace=[];weights_log=[]
    for ep in range(10):
        ids=torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed*100+ep)).split(32)
        mi=torch.randperm(len(mx),generator=torch.Generator().manual_seed(seed*1000+ep))
        for bi,ix in enumerate(ids):
            xb=tr[ix];cb=cf[ix]
            hidden=[]
            hook=student.adapter.register_forward_hook(lambda mod,inp,out:hidden.append(out))
            sn=student(xb);sc=student(cb);hook.remove()
            with torch.no_grad(): t=teacher(xb)
            mask=(torch.rand(xb.shape[:2])<.15)
            ss=window_self(sn,xb,mask)
            ls=components(t,sn,sc)
            compat=None;outer=None
            if ep<8 or mode=="meta_fixed" or constant_weights:
                w=(enabled/enabled.sum()).expand(len(ix),-1)
            else:
                def per_gradient(values):
                    dg=torch.autograd.grad(values.sum(),hidden,retain_graph=True,allow_unused=True)
                    grad=xb.new_zeros(len(xb),student.adapter.out_features,xb.size(-1))
                    for dz,inp in zip(dg,(xb,cb)):
                        if dz is not None:grad+=torch.einsum("bth,btd->bhd",dz.detach(),inp)
                    return grad.flatten(1)
                g0=per_gradient(ss)
                gv=torch.stack([per_gradient(ls[:,i]) for i in range(5)],1)
                compat=F.cosine_similarity(gv,g0[:,None,:],dim=-1)
                rel=1-t["logvar"].mean((1,2)).sigmoid()
                dis=(t["score"]-sn["score"].detach()).abs()
                err=F.smooth_l1_loss(sn["recon"],xb,reduction="none").mean((1,2)).detach()
                md=err.median(); hard=((err-md)/((err-md).abs().median()+1e-6)).sigmoid()
                # Each view receives its own compatibility input and its corresponding output logit.
                def weights():
                    inputs=torch.stack([rel[:,None].expand(-1,5),dis[:,None].expand(-1,5),
                        hard[:,None].expand(-1,5),torch.full_like(compat,(ep+1)/10),compat],dim=-1)
                    logits=ctl.net(inputs).diagonal(dim1=1,dim2=2)
                    return logits.masked_fill(~active[None,:],-torch.inf).softmax(-1)
                w=weights()
                virtual_grad=(g0+(gv*w[:,:,None]).sum(1)).mean(0).reshape_as(student.adapter.weight)
                virtual=student.adapter.weight.detach()-.0003*virtual_grad
                mb=mx[mi[(bi%2)*32:((bi%2)+1)*32]]
                out=functional_call(student,{"adapter.weight":virtual},(mb,))
                outer=window_self(out,mb,torch.rand(mb.shape[:2])<.15).mean()
                co.zero_grad()
                cg=torch.autograd.grad(outer,tuple(ctl.parameters()),allow_unused=False)
                for param,g in zip(ctl.parameters(),cg):param.grad=g
                co.step()
                # Use the inner weights whose virtual update was evaluated on the meta batch.
            loss=(ss+(ls*w.detach()).sum(1)).mean()
            so.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1);so.step()
            trace.append((ep+1,bi,float(loss.detach()),float(outer.detach()) if outer is not None else None))
            for i,sample in enumerate(ix.tolist()):
                weights_log.append([ep+1,bi,sample,*w[i].detach().tolist(),*(compat[i].tolist() if compat is not None else [None]*5)])
    pd.DataFrame(trace,columns=["epoch","batch","inner","outer"]).to_csv(dest/"loss.csv",index=False)
    pd.DataFrame(weights_log,columns=["epoch","batch","train_id",*TERMS,*["cos_"+k for k in TERMS]]).to_csv(dest/"weights.csv.gz",index=False)
    torch.save({"student":student.state_dict(),"controller":ctl.state_dict()},dest/"student.pt")
    student.eval()
    with torch.inference_mode():scores=torch.cat([student(chunk)["score"] for chunk in xx.split(64)]).numpy()
    assert np.isfinite(scores).all()
    tau=float(np.sort(scores[meta.partition=="cal"])[250])
    df=meta[["id"]].copy();df["score"]=scores;df["threshold"]=tau;df["alert"]=(scores>tau).astype(int)
    df.to_csv(dest/"student_scores.csv.gz",index=False,float_format="%.10g")
    (dest/"complete.json").write_text(json.dumps({"seed":seed,"variant":mode,"student_parameters":sum(t.numel() for t in student.parameters())}))
    print("completed",seed,mode,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--modes",nargs="+",default=["meta","meta_fixed"]+["meta_drop_"+t for t in TERMS]+["meta_nocf"])
    args=parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(meta_task,[(s,m) for m in args.modes for s in range(2026,2036)]))
