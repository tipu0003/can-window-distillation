"""Evaluate source structure and a 4,000-window, fixed-order prevalence stress test."""
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
import numpy as np
import pandas as pd
import torch,json
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from run import OUT, ROOT
import aegis_kd_reference_implementation as a

def main():
    torch.set_num_threads(2)
    features=["ID"]+[f"DATA_{i}" for i in range(8)]
    pp=json.loads((OUT/"preprocess.json").read_text())
    normal=pd.read_csv(ROOT/"data"/"decimal_benign.csv",usecols=features)[features].to_numpy()
    meta=pd.read_csv(OUT/"windows.csv")
    ids={p.stem.removeprefix("decimal_"):pd.read_csv(p,usecols=["ID"]).ID.to_numpy() for p in (ROOT/"data").glob("decimal_*.csv")}
    values=[]
    for row in meta.itertuples():
        if row.benign_row>=0: v=ids["benign"][row.benign_row:row.benign_row+64].copy()
        if row.k==64: v=ids[row.scenario][row.scenario_row:row.scenario_row+64]
        elif row.k>0:
            pos=list(map(int,row.positions.split()))
            v[pos]=ids[row.scenario][row.scenario_row:row.scenario_row+row.k]
        values.append(np.unique(v,return_counts=True)[1].max()/64)
    tau=np.sort(np.array(values)[meta.partition=="cal"])[250]
    pd.DataFrame({"id":meta.id,"score":values,"threshold":tau,"alert":np.array(values)>tau}).to_csv(OUT/"id_baseline.csv",index=False)
    start=pp["boundaries"][1]
    stream=normal[start:start+4000*64].reshape(4000,64,9).copy()
    assert len(stream)==4000
    rng=np.random.default_rng(61329)
    placed=np.array([203,1371,2582,3641])
    # Four event windows in four successive 1,000-window blocks.
    scenarios=["DoS","spoofing-GAS","spoofing-RPM","spoofing-SPEED"]
    labels=np.zeros(4000,dtype=int);labels[placed]=1
    info=[]
    for idx,scenario in zip(placed,scenarios):
        raw=pd.read_csv(ROOT/"data"/f"decimal_{scenario}.csv",usecols=features)[features].to_numpy()
        j=int(rng.integers(0,len(raw)-6));p=np.sort(rng.choice(64,6,replace=False))
        stream[idx,p]=raw[j:j+6]
        info.append([int(idx),scenario,j,p.tolist()])
    np.savez_compressed(OUT/"stream_manifest.npz",start=start,labels=labels)
    (OUT/"stream_events.json").write_text(json.dumps(info,indent=2))
    contiguous=normal[start:start+4000*64].reshape(4000,64,9)
    xf=np.concatenate((contiguous.mean(1),contiguous.std(1)),axis=1)
    # Separate blocks by original source interval in each fold; adjacent blocks can still be dependent.
    lb=(np.arange(4000)>=2000).astype(int); block=np.arange(4000)//100
    out=np.zeros(4000)
    for fold in range(5):
        test=block%5==fold
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000))
        clf.fit(xf[~test],lb[~test])
        out[test]=clf.predict_proba(xf[test])[:,1]
    pd.DataFrame({"window":np.arange(4000),"later_half":lb,"block":block,"score":out}).to_csv(OUT/"benign_source_control.csv.gz",index=False)
    x=torch.tensor(np.clip((stream-pp["median"])/np.array(pp["scale"]),-8,8),dtype=torch.float32)
    print("benign early/late OOF AUROC",roc_auc_score(lb,out),flush=True)
    for seed in range(2026,2036):
        dest=OUT/f"s{seed}_meta"
        student=a.MicroSSMStudent(9);student.load_state_dict(torch.load(dest/"student.pt",weights_only=True)["student"]);student.eval()
        tau=pd.read_csv(dest/"student_scores.csv.gz",nrows=1).threshold.iloc[0]
        with torch.inference_mode(): y=torch.cat([student(t)["score"] for t in x.split(32)]).numpy()
        pd.DataFrame({"window":np.arange(4000),"score":y,"threshold":tau,"alert":y>tau}).to_csv(dest/"stream.csv.gz",index=False,float_format="%.10g")
    print("stream evaluation complete",flush=True)
if __name__=="__main__":main()
