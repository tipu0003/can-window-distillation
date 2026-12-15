"""Passive evaluations of capture variation, sensor loss and controlled low-prevalence streams."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import json, time
import numpy as np,pandas as pd,torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from concurrent.futures import ProcessPoolExecutor
from learn import ROOT,a
def control(dom):
    e=ROOT/'evidence'/dom;d=json.loads((e/'design.json').read_text());fs=[];classes=[];fold=[];provenance=[]
    if dom=='iot':
        for c,n in enumerate(sorted(x for x in d['files'] if 'Benign' in x)):
            v=pd.read_csv(ROOT/'data'/n,usecols=d['features'])[d['features']].to_numpy(dtype='float64')
            blocks=np.linspace(0,len(v)//16-1,1024,dtype=int);x=v[blocks[:,None]*16+np.arange(16)]
            fs.extend(np.c_[x.mean(1),x.std(1)]);fold.extend(np.arange(1024)//32%5);classes.extend([c]*1024);provenance.extend([(n,int(i)*16) for i in blocks])
    else:
        meta=pd.read_csv(e/'windows.csv');raw=np.load(e/'raw_windows.npz')['x']
        for c,(n,g) in enumerate(meta[(meta.partition=='native')&(meta.k==0)].groupby('scenario',sort=True)):
            x=raw[g.id];fs.extend(np.c_[x.mean(1),x.std(1)]);fold.extend(g.segment%5);classes.extend([c]*len(g));provenance.extend(zip(g.scenario,g.source_row))
    fs=np.nan_to_num(np.array(fs),nan=0.,posinf=0.,neginf=0.);y=np.array(classes);fold=np.array(fold);pr=np.zeros((len(y),4))
    for k in range(5):
        test=fold==k;m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1))
        m.fit(fs[~test],y[~test]);pr[test]=m.predict_proba(fs[test])
    one=pd.DataFrame(provenance,columns=['source','row']);one['fold']=fold;one['class']=y
    for k in range(4):one['p'+str(k)]=pr[:,k]
    one.to_csv(e/'benign_source_oof.csv.gz',index=False)
    print('capture control',dom,balanced_accuracy_score(y,pr.argmax(1)),roc_auc_score(y,pr,multi_class='ovr'),flush=True)
def setup_stream():
    e=ROOT/'evidence'/'can';d=json.loads((e/'design.json').read_text());rawdir=ROOT/'data'/'ciciov'
    data={n:pd.read_csv(rawdir/n,usecols=d['features'])[d['features']].to_numpy(dtype='float32') for n in d['source_index']}
    train=d['train_file'];start=len(data[train])*3//4//64*64;N=4000;raw=data[train][start:start+N*64].reshape(N,64,9).copy()
    mix=[];info=[];names=[x for x in data if x!=train]
    for rep in range(12):
        rng=np.random.default_rng(99146+rep)
        for quart in range(4):
            index=quart*1000+rng.integers(0,1000);name=names[(rep+quart)%len(names)]
            loc=rng.integers(0,len(data[name])-5);p=np.sort(rng.choice(64,6,replace=False))
            w=raw[index].copy();w[p]=data[name][loc:loc+6];mix.append(w)
            info.append((rep,quart,int(index),name,int(loc),' '.join(map(str,p))))
    pd.DataFrame(info,columns=['replicate','quarter','block','scenario_file','source_row','positions']).to_csv(e/'rare_events.csv',index=False)
    zz=np.concatenate([raw,np.stack(mix)]);xx=np.clip((zz-np.array(d['median']))/np.array(d['scale']),-8,8).astype('float32')
    np.save(e/'rare_inputs.npy',xx)
def each(spec):
    dom,seed=spec;torch.set_num_threads(1)
    e=ROOT/'evidence'/dom;s=ROOT/'runs'/dom/str(seed)
    while not (s/'done.json').exists():time.sleep(3)
    with np.load(e/'design.npz') as z:train=torch.from_numpy(z['train']);xx=torch.from_numpy(z['x'])
    m=pd.read_csv(e/'windows.csv');student=a.MicroSSMStudent(xx.size(-1));teacher=a.GRMSSSMTeacher(xx.size(-1))
    teacher.load_state_dict(torch.load(s/'teacher.pt',weights_only=True));student.load_state_dict(torch.load(s/'adaptive.pt',weights_only=True)['student'])
    teacher.eval();student.eval()
    def score(model,x):
        with torch.inference_mode():return torch.cat([model(q)['score'] for q in x.split(96)]).numpy()
    cols={}; rows=[];plans=[];window_ids=[]
    with torch.inference_mode():
        # Representatives selected by label and row identity; no score-driven figure selection.
        sel=list(m[m.partition=='benign'].id.iloc[:8])
        group=m[m.partition.isin(['test','native'])]
        sel.extend(group.groupby('scenario',sort=True).id.first().tolist())
        for i in sel:
            xb=xx[i:i+1];t=teacher(xb);u=student(xb)
            h=torch.nn.functional.normalize(t['h'][...,:u['h'].size(-1)],dim=-1)
            v=torch.nn.functional.normalize(u['h'],dim=-1);cost=torch.cdist(h,v).square()
            plan=a.sinkhorn_transport(cost,.05,20)[0];plans.append(plan.numpy());window_ids.append(i)
        ids=np.arange(0,len(xx),4)
        for begin in range(0,len(ids),64):
            ii=ids[begin:begin+64];o=teacher(xx[ii]);r=o['router'].mean(1).numpy()
            rows.extend((int(i),*rj.tolist()) for i,rj in zip(ii,r))
        can_pair=torch.roll(train,1,0);pair=train.clone();pair[:,:,train.size(-1)//2:]=can_pair[:,:,train.size(-1)//2:]
        for mod,net in [('teacher',teacher),('student',student)]:
            cols[mod+'_train']=score(net,train);cols[mod+'_pair']=score(net,pair)
        if dom in ('can','hcrl'):
            for by in [1,4]:
                masked=xx.clone();masked[:,:,1:1+by]=0
                for k,net in [('teacher',teacher),('adaptive',student)]:cols[k+'_loss'+str(by)]=score(net,masked)
        if dom=='can':cols['rare']=score(student,torch.from_numpy(np.load(e/'rare_inputs.npy')))
    d=s/'diagnostic';d.mkdir(exist_ok=True)
    np.savez_compressed(d/'scores.npz',**cols)
    np.savez_compressed(d/'plans.npz',ids=np.array(window_ids),couplings=np.stack(plans))
    pd.DataFrame(rows,columns=['id','local','state','graph']).to_csv(d/'routing.csv.gz',index=False)
    (d/'complete.json').write_text(json.dumps({'domain':dom,'seed':seed}))
if __name__=='__main__':
    for dom in ['iot','hcrl']:control(dom)
    setup_stream()
    with ProcessPoolExecutor(2) as pool:list(pool.map(each,[(d,s) for s in range(2026,2036) for d in ['can','iot','unsw','hcrl']]))
