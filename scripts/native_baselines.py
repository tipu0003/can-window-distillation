"""Matched-budget benign next-record estimators and classical one-class comparators."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,time,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
class Forecast(nn.Module):
    def __init__(self,dim,mode):
        super().__init__();self.mode=mode;self.proj=nn.Linear(dim,32)
        if mode=='tcn':
            self.blocks=nn.ModuleList(nn.Conv1d(32,32,3,dilation=d) for d in [1,2,4])
        elif mode=='gru':self.cell=nn.GRU(32,32,batch_first=True)
        else:
            layer=nn.TransformerEncoderLayer(32,4,64,dropout=0,batch_first=True)
            self.attn=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.pos=nn.Parameter(torch.zeros(1,64,32))
        self.head=nn.Linear(32,dim)
    def forward(self,x):
        h=self.proj(x)
        if self.mode=='tcn':
            h=h.transpose(1,2)
            for layer in self.blocks:
                h=h+torch.nn.functional.gelu(layer(torch.nn.functional.pad(h,(2*layer.dilation[0],0))))
            h=h.transpose(1,2)
        elif self.mode=='gru':h=self.cell(h)[0]
        else:
            h=h+self.pos[:,:h.size(1)]
            mask=torch.ones((h.size(1),h.size(1)),device=h.device,dtype=torch.bool).triu(1)
            h=self.attn(h,mask=mask,is_causal=True)
        return self.head(h)
def main(domains):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    # Disable fused attention paths whose evaluation fast path can handle causal masks differently.
    torch.backends.mha.set_fastpath_enabled(False)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('FORECAST HARDWARE',device,torch.cuda.get_device_name() if device=='cuda' else '',flush=True)
    for dom in domains:
        root=ROOT/'evidence'/dom;dest=ROOT/'runs'/('references_'+dom);dest.mkdir(exist_ok=True)
        with np.load(root/'design.npz') as z: tr=torch.from_numpy(z['train']);xx=torch.from_numpy(z['x'])
        xf=tr.reshape(-1,tr.shape[-1]).numpy()
        mean=xf.mean(0);pca=PCA(n_components=.9,svd_solver='full').fit(xf)
        def summarize(x):return np.concatenate([x.mean(1),x.std(1),np.max(np.abs(x),axis=1)],axis=1)
        xc,tc=summarize(xx.numpy()),summarize(tr.numpy())
        flat=xx.reshape(-1,tr.shape[-1]).numpy()
        pscore=np.square(flat-pca.inverse_transform(pca.transform(flat))).mean(1).reshape(xx.shape[:2]).mean(1)
        np.savez_compressed(dest/'deterministic.npz',pca=pscore,absolute=np.abs(xx.numpy()).mean((1,2)))
        (dest/'pca.json').write_text(json.dumps({'components':int(pca.n_components_),'retained_variance':pca.explained_variance_ratio_.sum().item()}))
        np.savez_compressed(dest/'pca_model.npz',mean=pca.mean_,components=pca.components_)
        tr=tr.to(device);dim=tr.size(-1);epochs=20
        for seed in range(2026,2036):
            sub=dest/str(seed);sub.mkdir(exist_ok=True)
            if (sub/'done.json').exists():continue
            scores={};states={};rows=[]
            iso=IsolationForest(n_estimators=128,max_samples=min(256,len(tc)),random_state=seed,n_jobs=1).fit(tc)
            import joblib
            joblib.dump(iso,sub/'isolation.joblib',compress=3);scores['isolation']=-iso.score_samples(xc)
            for mode in ['tcn','gru','attention']:
                torch.manual_seed(seed); model=Forecast(dim,mode).to(device)
                opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
                for ep in range(epochs):
                    model.train();tot=torch.zeros((),device=device);start=time.perf_counter()
                    for ids in torch.randperm(len(tr),generator=torch.Generator().manual_seed(seed*101+ep)).split(32):
                        batch=tr[ids.to(device)];est=model(batch[:,:-1])
                        l=torch.nn.functional.smooth_l1_loss(est,batch[:,1:]);opt.zero_grad();l.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();tot+=l.detach()*len(batch)
                    rows.append((mode,ep+1,tot.item()/len(tr),time.perf_counter()-start))
                model.eval();res=[]
                with torch.inference_mode():
                    for b in xx.split(96):
                        b=b.to(device);o=model(b[:,:-1]);res.append((o-b[:,1:]).abs().mean((1,2)).cpu().numpy())
                scores[mode]=np.concatenate(res);torch.save(model.state_dict(),sub/(mode+'.pt'));states[mode]=sum(p.numel() for p in model.parameters())
            assert all(np.isfinite(s).all() for s in scores.values())
            np.savez_compressed(sub/'scores.npz',**scores)
            pd.DataFrame(rows,columns=['model','epoch','loss','seconds']).to_csv(sub/'training.csv',index=False)
            (sub/'done.json').write_text(json.dumps({'seed':seed,'parameters':states,'device':device,'epochs':epochs}))
            print('BASELINES',dom,seed,flush=True)
if __name__=='__main__':main(sys.argv[1:])
