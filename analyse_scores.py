"""Recompute empirical results from recorded model scores and frozen window labels."""
from pathlib import Path
from itertools import product
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
ROOT=Path(__file__).resolve().parent
def paired(a,b):
    # Round differences before assigning midranks to avoid floating-point tie breaking.
    d=np.round(np.array(a)-np.array(b),12); d=d[d!=0]
    if len(d)==0:return [0.,1.,0]
    r=rankdata(abs(d));s=float(np.sum(np.sign(d)*r))
    null=np.array([np.dot(signs,r) for signs in product([-1,1],repeat=len(d))])
    return [float(min(sum(r[d>0]),sum(r[d<0]))), float(np.mean(abs(null)>=abs(s)-1e-12)),len(d)]
def analyse(folder):
    w=pd.read_csv(folder/"windows.csv")
    with np.load(folder/"window_scores.npz") as z: a={k:z[k] for k in z.files}
    if (folder/"structural_scores.npz").exists():
        with np.load(folder/"structural_scores.npz") as z:a.update({k:z[k] for k in z.files})
    rows=[];families=[]; streamrows=[]
    for mode,sc in a.items():
        if mode in ("seed","stream"):continue
        if sc.ndim==1: sc=sc[None,:]
        for i,v in enumerate(sc):
            seed=a["seed"][i] if mode!="id_fraction" else -1
            cal=v[w.partition=="cal"];tau=np.sort(cal)[int(np.ceil((len(cal)+1)*.975))-1]
            alert=v>tau
            benign=(w.partition=="test")&(w.k==0)
            for k in [1,3,6,64]:
                positive=w.k==k; mask=positive|benign
                true=positive[mask];pred=alert[mask]
                real=alert[positive];tp=int(real.sum());fp=int(alert[benign].sum())
                first=w.loc[positive,"first"].to_numpy()
                delay=(63-first)[real]
                rows.append([mode,seed,k,tau,fp,int(benign.sum())-fp,tp,int(positive.sum())-tp,
                    f1_score(true,pred,average="macro"),roc_auc_score(true,v[mask]),average_precision_score(true,v[mask]),real.mean(),alert[benign].mean(),
                    np.median(delay) if len(delay) else np.nan])
                for fam,idx in w[positive].groupby("scenario").groups.items():
                    families.append([mode,seed,k,fam,int(alert[idx].sum()),len(idx)])
            if mode=="meta":
                stream=a["stream"][i]>tau
                y=np.zeros(len(stream),bool)
                for j,*_ in json.loads((folder/"stream_events.json").read_text()): y[j]=True
                for b in range(4):
                    sl=slice(b*1000,(b+1)*1000)
                    tp=int((y[sl]&stream[sl]).sum());fp=int((~y[sl]&stream[sl]).sum())
                    streamrows.append([seed,b,tp,fp,999-fp,1-tp])
    metrics=pd.DataFrame(rows,columns=["model","seed","k","threshold","fp","tn","tp","fn","f1","auc","ap","recall","fpr","median_delay"])
    metrics.to_csv(folder/"seed_metrics.csv",index=False)
    pd.DataFrame(families,columns=["model","seed","k","family","hits","n"]).to_csv(folder/"scenario_metrics.csv",index=False)
    streams=pd.DataFrame(streamrows,columns=["seed","block","tp","fp","tn","fn"]);streams.to_csv(folder/"stream_metrics.csv",index=False)
    print(metrics[metrics.k==64].groupby("model")[["f1","auc","ap","recall","fpr"]].agg(["mean","std"]).round(4).to_string())
    for name in ["meta","meta_fixed","teacher","id_fraction"]:
        print(name,metrics[metrics.model==name].groupby("k")[["recall","median_delay","f1"]].agg(["mean","std"]).round(4))
    print("PAIRED",paired(metrics.query('model=="meta" and k==64').f1, metrics.query('model=="meta_fixed" and k==64').f1))
    print("STREAM",streams.groupby("seed")[["tp","fp"]].sum().to_string())
    print("MCOPE",pd.read_csv(folder/"controller_observations.csv.gz").filter(like="cos_").agg(["min","max","mean"]).to_string())
if __name__=="__main__":
    import sys
    analyse(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
