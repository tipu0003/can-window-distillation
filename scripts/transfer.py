"""Reciprocal CAN transfer with frozen source preprocessing and nominally identical native inputs."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,torch
from learn import ROOT,self_loss,a
def restore_can():
    e=ROOT/'evidence'/'can';p=e/'raw_windows.npz'
    if p.is_file():return
    meta=json.loads((e/'design.json').read_text());d=ROOT/'data'/'ciciov'
    raw=[pd.read_csv(d/n,usecols=meta['features'])[meta['features']].to_numpy(dtype='float32') for n in meta['source_index']]
    with np.load(e/'row_manifest.npz') as z:
        rows=z['test_rows'];idx=z['test_source'];x=np.zeros((*rows.shape,9),dtype='float32')
        for num,records in enumerate(raw):
            mask=idx==num;x[mask]=records[rows[mask]]
        tr=raw[meta['source_index'].index(meta['train_file'])][z['train_rows']]
        mx=raw[meta['source_index'].index(meta['meta_file'])][z['meta_rows']]
    np.savez_compressed(p,x=x,train=tr,meta=mx)
def run(spec):
    src,dst,seed=spec;torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    e=ROOT/'evidence';out=ROOT/'runs'/('transfer_'+src+'_'+dst)/str(seed);out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists():return
    source=ROOT/'runs'/src/str(seed)
    while not (source/'done.json').is_file():time.sleep(4)
    inf=json.loads((e/src/'design.json').read_text())
    with np.load(e/dst/'raw_windows.npz') as z:
        transform=lambda q:torch.from_numpy(np.clip((q-np.array(inf['median']))/np.array(inf['scale']),-8,8).astype('float32'))
        x=transform(z['x']);tr=transform(z['train'])
    model=a.MicroSSMStudent(9)
    base=torch.load(source/'adaptive.pt',weights_only=True)['student'];counts=[0,4,19,38,96,384]
    nested=np.random.default_rng(47111).permutation(len(tr));scores={};records=[]
    for size in counts:
        torch.manual_seed(seed+14000);model.load_state_dict(base)
        for n,p in model.named_parameters():p.requires_grad_(n in ('adapter.weight','adapter.bias'))
        if size:
            opt=torch.optim.AdamW(model.adapter.parameters(),lr=.0003,weight_decay=.0001);model.train()
            subset=tr[nested[:size]]
            for step in range(64):
                xb=subset[torch.randperm(size)[:min(size,32)]];mask=torch.rand(xb.shape[:2])<.15
                pred=model(xb.masked_fill(mask[:,:,None],0))
                l=self_loss(pred,xb,mask).mean();opt.zero_grad();l.backward();opt.step()
                records.append((size,step+1,l.item()))
        model.eval()
        with torch.inference_mode():scores['n'+str(size)]=torch.cat([model(q)['score'] for q in x.split(128)]).numpy()
        if size:torch.save(model.adapter.state_dict(),out/('adapter_'+str(size)+'.pt'))
    with np.load(source/'scores.npz') as z:sc=z['adaptive']
    sr=pd.read_csv(e/src/'windows.csv')
    tau=np.sort(sc[sr.partition=='cal'])[250].item()
    assert all(np.isfinite(v).all() for v in scores.values())
    np.savez_compressed(out/'scores.npz',**scores);np.save(out/'nested_windows.npy',nested)
    pd.DataFrame(records,columns=['n_target','step','loss']).to_csv(out/'training.csv',index=False)
    (out/'done.json').write_text(json.dumps({'seed':seed,'source_threshold':tau,'n_updates_per_positive_budget':64,'frozen_scaler':src}))
    print('TRANSFER',src,dst,seed,flush=True)
if __name__=='__main__':
    restore_can()
    while not (ROOT/'evidence'/'hcrl'/'design.json').exists():time.sleep(5)
    for dom in ('can','hcrl'):
        folder=ROOT/'evidence'/dom
        with np.load(folder/'raw_windows.npz') as zz:raw=zz['x']
        np.save(folder/'identifier_scores.npy',np.array([np.unique(w[:,0],return_counts=True)[1].max()/w.shape[0] for w in raw]))
    with ProcessPoolExecutor(3) as pool:list(pool.map(run,[(s,t,i) for i in range(2026,2036) for s,t in [('can','hcrl'),('hcrl','can')]]))
