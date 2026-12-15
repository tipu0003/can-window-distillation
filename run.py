"""Matched-seed comparisons using the archived network blocks and five transfer terms."""
import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import argparse, json, time, hashlib, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score
import aegis_kd_reference_implementation as a

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"observations"
TERMS=["score","ot","graph","unc","rank"]
def run(spec):
    seed,mode=spec
    dest=OUT/f"s{seed}_{mode}"
    dest.mkdir(exist_ok=True)
    if (dest/"complete.json").exists(): return
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    with np.load(OUT/"features.npz") as data:
        tr=torch.from_numpy(data["train"]); x=torch.from_numpy(data["x"])
    meta=pd.read_csv(OUT/"windows.csv")
    cfg=a.AEGISConfig(device="cpu")
    cf=tr.clone()
    rng=np.random.default_rng(seed)
    ii=rng.choice(len(tr),size=round(0.30*len(tr)),replace=False)
    donors=rng.integers(0,len(tr),size=len(ii))
    cf[ii,:,1:]=tr[donors,:,1:]
    teach=a.GRMSSSMTeacher(input_dim=9,hidden_dim=64,num_groups=8)
    teacherfile=OUT/f"teacher_{seed}{'_nocf' if mode=='nocf' else ''}.pt"
    def batches(epoch):
        return torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed*100+epoch)).split(32)
    trace=[]
    if mode in ("adaptive","nocf"):
        opt=torch.optim.AdamW(teach.parameters(),lr=cfg.lr_teacher,weight_decay=1e-4)
        for epoch in range(10):
            teach.train()
            for bi,ids in enumerate(batches(epoch)):
                xb=tr[ids]; o=teach(xb); oc=teach(cf[ids])
                bal=(o["router"].mean((0,1))-1/3).square().sum()
                rank=F.relu(.2-oc["score"]+o["score"]).mean()
                l=a.masked_reconstruction_loss(o["recon"],xb,.15)+.30*F.smooth_l1_loss(o["next"][:,:-1],xb[:,1:])+.20*a.contrastive_normal_loss(o["h"])+.05*bal
                if mode!="nocf": l=l+.25*rank
                opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(teach.parameters(),1.0);opt.step()
                trace.append(("teacher",epoch+1,bi,float(l.detach())))
        torch.save(teach.state_dict(),teacherfile)
    else: teach.load_state_dict(torch.load(teacherfile,map_location="cpu",weights_only=True))
    teach.eval()
    torch.manual_seed(seed+10000)
    student=a.MicroSSMStudent(9)
    ctl=a.MARDC()
    opt=torch.optim.AdamW(student.parameters(),lr=cfg.lr_student,weight_decay=1e-4)
    copt=torch.optim.AdamW(ctl.parameters(),lr=cfg.lr_mardc,weight_decay=1e-5)
    enabled=torch.tensor([mode!="drop_"+t and not (mode=="nocf" and t=="rank") for t in TERMS])
    for epoch in range(10):
        student.train();ctl.train()
        for bi,ids in enumerate(batches(epoch)):
            xb=tr[ids]
            with torch.no_grad(): to=teach(xb)
            so=student(xb); co=student(cf[ids])
            ls=a.masked_reconstruction_loss(so["recon"],xb,.15)+.15*a.heteroscedastic_nll(so["mu"],so["logvar"],xb)
            comp=torch.stack(a.rumot_losses(to,so,xb,cf[ids],co,cfg))
            if epoch < 8 or mode=="fixed":
                weights=enabled.float()/enabled.sum()
            else:
                rel=1-to["logvar"].mean((1,2)).sigmoid()
                dis=(to["score"]-so["score"].detach()).abs()
                err=F.smooth_l1_loss(so["recon"],xb,reduction="none").mean((1,2)).detach()
                med=err.median(); hard=torch.sigmoid((err-med)/((err-med).abs().median()+1e-6))
                ws=ctl(rel,dis,hard,(epoch+1)/10,torch.full_like(rel,.5))*enabled
                weights=(ws/ws.sum(-1,keepdim=True)).mean(0)
            loss=ls if mode=="self" else ls+(weights*comp).sum()
            opt.zero_grad();copt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(),1.0);opt.step()
            if epoch>=8 and mode not in ("fixed","self"):copt.step()
            trace.append(("student",epoch+1,bi,float(loss.detach())))
    pd.DataFrame(trace,columns=["network","epoch","batch","loss"]).to_csv(dest/"loss.csv",index=False)
    torch.save({"student":student.state_dict(),"controller":ctl.state_dict()},dest/"student.pt")
    def score(model,name):
        model.eval()
        with torch.inference_mode(): scores=torch.cat([model(part)["score"] for part in x.split(64)]).numpy()
        assert np.isfinite(scores).all()
        tau=float(np.sort(scores[meta.partition=="cal"])[250])
        frame=meta[["id"]].copy();frame["score"]=scores;frame["threshold"]=tau
        frame["alert"]=(scores>tau).astype(int)
        frame.to_csv(dest/f"{name}_scores.csv.gz",index=False,float_format="%.10g")
    score(student,"student")
    if mode=="adaptive":score(teach,"teacher")
    (dest/"complete.json").write_text(json.dumps({"seed":seed,"variant":mode,"student_parameters":sum(t.numel() for t in student.parameters()),"teacher_parameters":sum(t.numel() for t in teach.parameters()),"torch":torch.__version__}))
    print(f"completed {seed} {mode}",flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--phase",choices=["main","rest"],required=True);ap.add_argument("--workers",type=int,default=5);args=ap.parse_args()
    modes=["adaptive"] if args.phase=="main" else ["fixed","drop_score","drop_ot","drop_graph","drop_unc","drop_rank","nocf","self"]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run,[(seed,m) for m in modes for seed in range(2026,2036)]))
