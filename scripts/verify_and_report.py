"""Independently recompute primary metrics and produce the matched-workstation tables."""
from pathlib import Path
import json,time,sys
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,average_precision_score,roc_auc_score
from final_summaries import ROOT,E,R,S,DOMAINS,SEEDS,compute,transfer_archive
def run():
    h=E/'workstation'
    while not (h/'complete.json').is_file() or not (E/'readout_metrics.csv').is_file():time.sleep(8)
    table=compute(True);checks=[]
    for d in DOMAINS:
        e=E/d;meta=pd.read_csv(e/'windows.csv');info=json.loads((e/'design.json').read_text())
        if d=='hcrl':mask=meta.partition=='native';c='native'
        else:mask=(meta.partition=='benign')|((meta.partition=='test')&(meta.k==info['length']));c=str(info['length'])
        y=np.array(meta.loc[mask,'k']>0);cal=meta.partition=='cal'
        for seed in SEEDS:
            with np.load(R/d/str(seed)/'scores.npz') as z:
                for mod in ('teacher','fixed','adaptive'):
                    s=z[mod];tau=np.partition(s[cal],250)[250];f=f1_score(y,s[mask]>tau,average='macro');ap=average_precision_score(y,s[mask]);auc=roc_auc_score(y,s[mask])
                    row=table[(table.dataset==d)&(table.seed==seed)&(table.model==mod)&(table.condition==c)].iloc[0]
                    assert np.allclose([f,ap,auc,tau],[row.f1,row.ap,row.auroc,row.threshold],rtol=1e-6,atol=1e-8)
                    checks.append((d,seed,mod,f,ap,auc,tau))
    pd.DataFrame(checks,columns=['dataset','seed','model','f1','ap','auroc','threshold']).to_csv(S/'independent_check.csv',index=False)
    # External CAN test and primary release sizes.
    m=pd.read_csv(E/'can'/'windows.csv');selected=np.asarray((m.partition=='benign')|((m.partition=='test')&(m.k==64)))
    lat=pd.read_csv(h/'latency.csv.gz');eng=pd.read_csv(h/'energy.csv');mem=pd.read_csv(h/'gpu_allocator.csv')
    op=pd.read_csv(h/'operator_events.csv.gz');out=[];tops=[]
    with np.load(h/'precision_check.npz') as z:
        for name in ['teacher','adaptive','compact','tcn','gru','attention']:
            v=z[name+'_cpu'];u=z[name+'_cuda'];t=np.sort(v[m.partition=='cal'])[250]
            if name=='compact':
                ref=np.load(R/'interventions'/'compact'/'2026'/'scores.npz')['student']
            elif name in ['teacher','adaptive']:ref=np.load(R/'can'/'2026'/'scores.npz')[name]
            else:ref=np.load(R/'references_can'/'2026'/'scores.npz')[name]
            disagreement=np.mean((u[selected]>t)!=(v[selected]>t));diff=float(np.max(abs(u-v)))
            for device in ['cpu','cuda']:
                sel=lat[(lat.model==name)&(lat.device==device)];rr=sel[sel.batch==1];q=sel[sel.batch==32]
                med=rr.groupby('repeat').ms.median()
                energy=eng[eng.model==name] if len(eng) else eng
                data=dict(model=name,device=device,median_ms=rr.ms.median(),p95_ms=rr.ms.quantile(.95),median_repeat_sd=med.std(),throughput=32000/q.ms.median(),largest_abs_score_difference=diff,decision_disagreement=disagreement,ref_difference=float(np.max(abs(v-ref))),memory_extra_bytes=mem[(mem.model==name)&(mem.batch==1)].extra_bytes.iloc[0] if device=='cuda' else np.nan)
                if device=='cuda' and len(energy):
                    for k in ['gross_mj','idle_subtracted_mj','idle_w']:data[k]=energy[k].mean();data[k+'_sd']=energy[k].std()
                out.append(data)
                o=op[(op.device==device)&(op.model==name)].copy()
                fld='self_device_us' if device=='cuda' and o.self_device_us.sum()>0 else 'self_cpu_us'
                o['clock']=fld;o['share']=o[fld]/max(o[fld].sum(),1e-10)
                tops.extend(o.nlargest(3,fld).to_dict('records'))
    pd.DataFrame(out).to_csv(S/'hardware.csv',index=False)
    pd.DataFrame(tops).to_csv(S/'operators.csv',index=False)
    (S/'hardware_device.json').write_text((h/'device.json').read_text())
    (S/'complete.json').write_text(json.dumps({'primary_observations_verified':len(checks),'fresh_full_fits':120,'forecasters':120,'ablation_conditions':110,'transfer_positive_budget_fits':100,'readouts':len(pd.read_csv(S/'readouts.csv'))}))
    transfer_archive()
if __name__=='__main__':run()
