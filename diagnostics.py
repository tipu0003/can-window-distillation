"""Evaluate the reconstruction-only control and fixed payload-channel loss on held-out observations."""
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import torch,numpy as np,pandas as pd
import aegis_kd_reference_implementation as a
from run import OUT,ROOT
def main():
    torch.set_num_threads(2)
    meta=pd.read_csv(OUT/"windows.csv")
    with np.load(OUT/"features.npz") as z:x=torch.from_numpy(z["x"])
    exp=ROOT/"evidence_export"
    arrays={};rows=[]
    for seed in range(2026,2036):
        for mode in ["self","meta","meta_fixed","teacher"]:
            if mode=="teacher":
                net=a.GRMSSSMTeacher(9);net.load_state_dict(torch.load(OUT/f"teacher_{seed}.pt",weights_only=True))
            else:
                net=a.MicroSSMStudent(9);net.load_state_dict(torch.load(OUT/f"s{seed}_{mode}"/"student.pt",weights_only=True)["student"])
            net.eval()
            for bad in [False,True]:
                test=x.clone()
                if bad:test[:,:,1]=0
                with torch.inference_mode():
                    chunks=[]
                    for v in test.split(64):
                        o=net(v);score=(o["recon"]-v).abs().mean((1,2)) if mode=="self" else o["score"]
                        chunks.append(score)
                    v=torch.cat(chunks).numpy()
                name=("reconstruction" if mode=="self" else mode)+("_channel_loss" if bad else "")
                arrays.setdefault(name,[]).append(v)
                if not bad:tau=np.sort(v[meta.partition=="cal"])[250]
                for k in (1,3,6,64):
                    pos=meta.k==k;n=(meta.partition=="test")&(meta.k==0)
                    rows.append((seed,name,k,tau,int((v[pos]>tau).sum()),int((v[n]>tau).sum())))
    np.savez_compressed(exp/"diagnostic_scores.npz",**{k:np.stack(v) for k,v in arrays.items()})
    df=pd.DataFrame(rows,columns=["seed","variant","k","clean_threshold","tp","fp"])
    df.to_csv(exp/"diagnostic_metrics.csv",index=False)
    print(df[df.k==64].groupby("variant")[["tp","fp"]].agg(["mean","std"]).round(2).to_string())
if __name__=="__main__":main()
