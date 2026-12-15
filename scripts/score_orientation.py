"""Exploratory readouts from the unchanged fitted networks, with benign-only centring."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json
import numpy as np,pandas as pd,torch
from concurrent.futures import ProcessPoolExecutor
from learn import ROOT,a
from summarize import threshold,metrics,conditions
def test(spec):
    dom,seed=spec;torch.set_num_threads(1)
    e=ROOT/'evidence'/dom;r=ROOT/'runs'/dom/str(seed);out=r/'readout';out.mkdir(exist_ok=True)
    d=json.loads((e/'design.json').read_text());m=pd.read_csv(e/'windows.csv');y=m.k.to_numpy()>0
    with np.load(e/'design.npz') as z:xx=torch.from_numpy(z['x']);mx=torch.from_numpy(z['meta'])
    rows=[];values={}
    for key,mod in [('teacher',a.GRMSSSMTeacher(xx.size(-1))),('fixed',a.MicroSSMStudent(xx.size(-1))),('adaptive',a.MicroSSMStudent(xx.size(-1)))]:
        state=torch.load(r/(key+'.pt'),weights_only=True);mod.load_state_dict(state.get('student',state));mod.eval()
        with torch.inference_mode():
            centre=np.median(torch.cat([mod(b)['score'] for b in mx.split(64)]).numpy())
            u=[];res=[]
            for b in xx.split(128):
                q=mod(b);u.extend(q['score'].tolist());res.extend((q['recon']-b).abs().mean((1,2)).tolist())
        u=np.asarray(u,dtype=np.float32)
        for readout,s in [('upper',u),('distance',np.abs(u-centre)),('reconstruction',np.array(res))]:
            values[key+'_'+readout]=s
            t=threshold(s,m)
            for cond,mask in conditions(dom,m,d):rows.append(dict(dataset=dom,seed=seed,model=key,readout=readout,condition=cond,centre=centre,**metrics(y[mask],s[mask],t)))
    np.savez_compressed(out/'scores.npz',**values);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    return str(out/'metrics.csv')
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:paths=list(pool.map(test,[(d,s) for s in range(2026,2036) for d in ['can','iot','unsw','hcrl']]))
    pd.concat([pd.read_csv(p) for p in paths]).to_csv(ROOT/'evidence'/'readout_metrics.csv',index=False)
