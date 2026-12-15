"""Construct row-disjoint CAN evaluation windows with a reproducible record manifest."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "observations"
OUT.mkdir(exist_ok=True)
features = ["ID"] + [f"DATA_{i}" for i in range(8)]
def read(path):
    return pd.read_csv(path, usecols=features)[features].to_numpy(dtype=np.float32)
def select(length, count):
    return np.linspace(0, length // 64 - 1, count, dtype=int) * 64
def take(arr, starts):
    return arr[starts[:, None] + np.arange(64)]
normal = read(DATA / "decimal_benign.csv")
N = len(normal)
# Cuts on the 64-row grid. Each selected window contains consecutive source rows.
cut1, cut2 = (N // 2 // 64) * 64, (N * 3 // 4 // 64) * 64
train_start = select(cut1, 128)
cal_start = cut1 + select(cut2-cut1, 256)
test_start = cut2 + select(N-cut2, 512)
train, cal, test = (take(normal, a) for a in (train_start, cal_start, test_start))
median = np.median(train.reshape(-1,9),axis=0)
q1,q3=np.percentile(train.reshape(-1,9), [25,75],axis=0)
scale=np.maximum(q3-q1,1)
def transform(x):
    return np.clip((x-median)/scale,-8,8).astype(np.float32)
rows=[]; X=[]
def append(part, scenario, k, beg, abeg, first, positions, window):
    rows.append((len(rows),part,scenario,k,beg,abeg,first," ".join(map(str,positions))))
    X.append(window)
for role,starts,windows in (("cal",cal_start,cal),("test",test_start,test)):
    for s,w in zip(starts,windows):append(role,"benign",0,int(s),-1,-1,[],w)
rng=np.random.default_rng(14073)
for ix,file in enumerate(sorted(p for p in DATA.glob("decimal_*.csv") if "benign" not in p.name)):
    attack=read(file)
    scenario=file.stem.removeprefix("decimal_")
    for j,(s,w) in enumerate(zip(select(len(attack),64),take(attack,select(len(attack),64)))):
        append("test",scenario,64,-1,int(s),0,range(64),w)
        idx=ix*64+j
        perm=rng.permutation(64)
        for k in [1,3,6]:
            pos=np.sort(perm[:k])
            mixed=test[idx].copy()
            mixed[pos]=w[:k]
            append("test",scenario,k,int(test_start[idx]),int(s),int(pos[0]),pos,mixed)
m=pd.DataFrame(rows,columns=["id","partition","scenario","k","benign_row","scenario_row","first","positions"])
m.to_csv(OUT / "windows.csv",index=False)
pd.DataFrame({"train_row":train_start}).to_csv(OUT/"training_windows.csv",index=False)
np.savez(OUT/"features.npz",train=transform(train),x=transform(np.stack(X)))
(OUT/"preprocess.json").write_text(json.dumps({"features":features,"N":N,"boundaries":[cut1,cut2],"median":median.tolist(),"scale":scale.tolist(),"mixing_seed":14073},indent=2))
print(m.groupby(["partition","k"]).size())
