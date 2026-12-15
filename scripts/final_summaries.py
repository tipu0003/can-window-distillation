"""Generate all numerical manuscript tables from the recorded model scores and trace files."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,itertools,sys,math,hashlib,base64,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score,precision_recall_curve
ROOT=Path(__file__).resolve().parents[1]; E=ROOT/'evidence'; R=ROOT/'runs'; S=ROOT/'summaries';S.mkdir(exist_ok=True)
SEEDS=range(2026,2036);DOMAINS=['can','iot','unsw','hcrl']
def threshold(s,m,alpha=.025):
    v=np.sort(s[m.partition=='cal']);rank=math.ceil((len(v)+1)*(1-alpha))
    return (np.inf if rank>len(v) else v[rank-1])
def metrics(y,s,tau,ranking=True):
    y=np.asarray(y,dtype=bool);s=np.asarray(s);p=s>tau
    tn,fp,fn,tp=[int(q.sum()) for q in [~y&~p,~y&p,y&~p,y&p]]
    div=lambda a,b:a/b if b else 0.
    f1=(div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn))/2
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,threshold=tau,f1=f1,recall=div(tp,tp+fn),fpr=div(fp,fp+tn),precision=div(tp,tp+fp),auroc=roc_auc_score(y,s) if ranking and len(set(y))==2 else np.nan,ap=average_precision_score(y,s) if ranking and y.any() else np.nan)
def conditions(d,m,info):
    if d!='hcrl':
        for k in [info['length']]+info['mixes']:
            yield str(k),np.asarray((m.partition=='benign')|((m.partition=='test')&(m.k==k)))
    if d in ['hcrl','unsw']:yield 'native',np.asarray(m.partition=='native')
def loadref(d,i):
    with np.load(R/('references_'+d)/str(i)/'scores.npz') as z:v=dict(z.items())
    with np.load(R/('references_'+d)/'deterministic.npz') as z:v.update(z.items())
    return v
def exact(x):
    d=np.asarray(x);d=d[d!=0];n=len(d)
    if not n:return 0.,1.,0
    ranks=rankdata(abs(d));stat=min(ranks[d>0].sum(),ranks[d<0].sum());sums=np.array(list(itertools.product([0,1],repeat=n)))@ranks
    return stat,min(1.,2*np.mean(sums<=stat+1e-9)),n
def compute(require_all=False):
    stats=[];byfam=[];sweeps=[];seeds=[];ctrls=[];types=[];pairs=[];streams=[];ses=[];event=[];adapt=[];abls=[];ranks=[];routes=[];caps=[];chs=[];prc=[];bst=[];protocol={};checks=[];trainhist=[];transport=[];diagn=[]
    for d in DOMAINS:
        e=E/d;info=json.loads((e/'design.json').read_text());m=pd.read_csv(e/'windows.csv'); y=(m.k.to_numpy()>0)
        protocol[d]=info
        if d in ['iot','hcrl'] and (e/'benign_source_oof.csv.gz').is_file():
            q=pd.read_csv(e/'benign_source_oof.csv.gz');p=q[['p0','p1','p2','p3']]
            caps.append(dict(dataset=d,n=len(q),acc=balanced_accuracy_score(q['class'],p.to_numpy().argmax(1)),auc=roc_auc_score(q['class'],p,multi_class='ovr')))
        for i in SEEDS:
            r=R/d/str(i)
            if not ((r/'done.json').exists() and (R/('references_'+d)/str(i)/'done.json').exists()):
                if require_all:raise ValueError(f'missing {d} {i}')
                continue
            scores=loadref(d,i)
            with np.load(r/'scores.npz') as z:scores.update(z.items())
            if d in ('can','hcrl'):
                idscore=np.load(e/'identifier_scores.npy')
                scores['identifier']=idscore
            primary='native' if d=='hcrl' else str(info['length'])
            for mod,sc in scores.items():
                tau=threshold(sc,m)
                for name,sel in conditions(d,m,info):
                    val=metrics(y[sel],sc[sel],tau);stats.append(dict(dataset=d,model=mod,seed=i,condition=name,**val))
                    if name==primary and mod in ['fixed','adaptive','teacher','gru','tcn','attention','isolation']:
                        rec=val.copy();seeds.append(dict(dataset=d,model=mod,seed=i,**rec))
                        if mod in ('adaptive','fixed','isolation'):
                            pp,rr,_=precision_recall_curve(y[sel],sc[sel])
                            for zt in np.linspace(0,1,21):prc.append((d,mod,i,zt,np.max(pp[rr>=zt]) if (rr>=zt).any() else 0))
                    if mod=='adaptive' and name==primary:
                        for alpha in [.005,.01,.025,.05,.10]:
                            v=metrics(y[sel],sc[sel],threshold(sc,m,alpha),False)
                            sweeps.append(dict(dataset=d,seed=i,alpha=alpha,**v))
                if mod=='adaptive':
                    if d=='hcrl':
                        gidx=[]
                        for (case,sg),g in m[m.partition=='native'].groupby(['scenario','segment'],sort=False):
                            ix=g.id.to_numpy();v=metrics(y[ix],sc[ix],tau,False);ses.append(dict(seed=i,scenario=case,segment=sg,**v));gidx.append((case,sg,ix))
                        ev=pd.read_csv(e/'events.csv')
                        for row in ev.itertuples():
                            if row.censored:continue
                            idx=np.arange(row.first_window,row.last_window+1)
                            found=idx[(sc[idx]>tau)&(m.end_s.to_numpy()[idx]>=row.first_s)]
                            delay=(float(m.end_s.iloc[found[0]])-row.first_s)*1000 if len(found) else np.nan
                            event.append(dict(seed=i,scenario=row.scenario,segment=row.segment,first=row.first_window,last=row.last_window,hit=int(len(found)>0),delay_ms=delay))
                    elif d!='hcrl':
                        for (cat,k),gg in m[m.partition=='test'].groupby(['scenario','k']):
                            ix=gg.id.to_numpy();byfam.append((d,i,cat,k,len(ix),np.mean(sc[ix]>tau)))
            if (r/'training.csv').exists():
                q=pd.read_csv(r/'training.csv');q['dataset']=d;q['seed']=i;trainhist.append(q)
            obs=np.load(r/'controller.npz')['values']
            for j,k in enumerate(['score','transport','graph','moment','rank']):
                ctrls.append((d,i,k,obs[:,3+j].mean(),obs[:,3+j].std(),obs[:,8+j].mean(),obs[:,8+j].min(),obs[:,8+j].max()))
            diag=r/'diagnostic'
            if (diag/'complete.json').is_file():
                z=np.load(diag/'scores.npz')
                for k in ['teacher','student']:
                    delta=z[k+'_pair']-z[k+'_train'];pairs.append((d,i,k,len(delta),np.mean(delta>=.2),np.median(delta)))
                rlog=pd.read_csv(diag/'routing.csv.gz');part=m.loc[rlog.id,'partition'].to_numpy()
                for group in np.unique(part):
                    mean=rlog.loc[part==group,['local','state','graph']].mean().tolist();routes.append((d,i,group,*mean))
                plan=np.load(diag/'plans.npz');pm=plan['couplings'];width=pm.shape[1];sum1=pm.sum(2);sum2=pm.sum(1)
                transport.append((d,i,len(pm),np.mean(abs(sum1-1/width)),np.mean(abs(sum2-1/width)),np.mean(-(pm*np.log(pm.clip(1e-30))).sum((1,2)))))
                if i==2026 and d=='can':np.savez_compressed(S/'measured_plan.npz',window_id=plan['ids'][0],coupling=pm[0])
                if d in ['can','hcrl']:
                    sel=dict(conditions(d,m,info))[primary]
                    for k in ['teacher','adaptive']:
                        for cnt in [0,1,4]:
                            sc=scores[k] if not cnt else z[k+'_loss'+str(cnt)]
                            chs.append(dict(dataset=d,seed=i,model=k,lost=cnt,**metrics(y[sel],sc[sel],threshold(scores[k],m),False)))
                if d=='can':
                    rr=z['rare'];ev=pd.read_csv(e/'rare_events.csv');tau=threshold(scores['adaptive'],m)
                    for rep,g in ev.groupby('replicate'):
                        b=rr[:4000].copy();idx=g.block.to_numpy();b[idx]=rr[4000+g.index.to_numpy()]
                        lab=np.zeros(4000,dtype=bool);lab[idx]=True
                        streams.append(dict(seed=i,replicate=rep,**metrics(lab,b,tau,False)))
            elif require_all:raise ValueError('missing diagnostics '+d+str(i))
            if d=='can':
                for mode in ['drop_score','drop_transport','drop_graph','drop_moment','drop_rank','no_pairs','compact','compact_fixed','no_local','no_state','no_graph']:
                    pr=R/'interventions'/mode/str(i)
                    if not (pr/'done.json').is_file():
                        if require_all:raise ValueError(f'missing {mode} {i}')
                        continue
                    with np.load(pr/'scores.npz') as zi: sc=zi['teacher' if mode in ['no_local','no_state','no_graph'] else 'student']
                    for name,sel in conditions(d,m,info):
                        abls.append(dict(model=mode,seed=i,condition=name,**metrics(y[sel],sc[sel],threshold(sc,m))))
            if d in ['can','hcrl']:
                src='can' if d=='hcrl' else 'hcrl';pr=R/('transfer_'+src+'_'+d)/str(i)
                if (pr/'done.json').is_file():
                    source_tau=json.loads((pr/'done.json').read_text())['source_threshold'];dz=np.load(pr/'scores.npz')
                    for n in [0,4,19,38,96,384]:
                        sc=dz['n'+str(n)]
                        for how,tau in [('source',source_tau),('target',threshold(sc,m))]:
                            if n and how=='source':continue
                            for name,sel in conditions(d,m,info):
                                adapt.append(dict(source=src,target=d,n=n,cal=how,seed=i,condition=name,**metrics(y[sel],sc[sel],tau)))
                elif require_all:raise ValueError('missing transfer '+src+str(i))
    main=pd.DataFrame(stats)
    for d in main.dataset.unique():
        size=protocol[d]['length'];c='native' if d=='hcrl' else str(size)
        wide=main[(main.dataset==d)&(main.condition==c)].pivot(index='seed',columns='model',values='f1')
        delta=(wide.adaptive-wide.fixed).to_numpy();w,p,n=exact(delta);ranks.append(dict(dataset=d,n=len(delta),nonzero=n,w=w,p=p,difference=delta.mean(),positive=int(sum(delta>0)),negative=int(sum(delta<0)),ties=int(sum(delta==0))))
    table=pd.DataFrame(ranks).sort_values('p')
    if len(table):table['p_holm']=np.minimum(1,np.maximum.accumulate(table.p.to_numpy()*np.arange(len(table),0,-1)))
    # Confidence intervals conditional on the sampled HCRL segments; retain seed pairing by averaging counts before resampling.
    sess=pd.DataFrame(ses)
    if len(sess):
        cube=sess.groupby(['scenario','segment'])[['tp','fp','tn','fn']].mean().to_numpy().reshape(4,8,4)
        rng=np.random.default_rng(256801);ii=rng.integers(0,8,size=(2000,4,8));v=cube[np.arange(4)[None,:,None],ii,:].sum((1,2))
        tp,fp,tn,fn=v.T
        for name,q in [('recall',tp/(tp+fn)),('fpr',fp/(fp+tn)),('precision',tp/(tp+fp)),('macro_f1',tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn))]:bst.append((name,*np.quantile(q,[.025,.975])))
    (S/'protocol.json').write_text(json.dumps(protocol))
    for name,df in [('metrics',main),('seeds',pd.DataFrame(seeds)),('tests',table),('sweep',pd.DataFrame(sweeps)),('ablation',pd.DataFrame(abls)),('transfer',pd.DataFrame(adapt)),('rare',pd.DataFrame(streams)),('hardware_loss',pd.DataFrame(chs)),('events',pd.DataFrame(event)),('segments',sess),('captures',pd.DataFrame(caps)),('training',pd.concat(trainhist) if trainhist else pd.DataFrame()),('cluster_ci',pd.DataFrame(bst,columns=['measure','lower','upper'])),('scenarios',pd.DataFrame(byfam,columns=['dataset','seed','scenario','k','n','recall'])),('coupling',pd.DataFrame(transport,columns=['dataset','seed','n','row_error','col_error','entropy'])),('routes',pd.DataFrame(routes,columns=['dataset','seed','partition','local','state','graph'])),('pair_margins',pd.DataFrame(pairs,columns=['dataset','seed','model','n','satisfied','median_margin'])),('controller',pd.DataFrame(ctrls,columns=['dataset','seed','view','weight','weight_sd','cos_mean','cos_min','cos_max'])),('pr',pd.DataFrame(prc,columns=['dataset','model','seed','recall','interp_precision']))]:
        df.to_csv(S/(name+'.csv'),index=False,float_format='%.9g')
    if (E/'readout_metrics.csv').is_file():
        import shutil
        shutil.copy2(E/'readout_metrics.csv',S/'readouts.csv')
    elif require_all:raise ValueError('missing readout metrics')
    if require_all:
        assert len(main)>1000 and len(ranks)==4 and len(abls)==440 and len(streams)==120 and len(caps)==2 and len(adapt)==350 and len(ses)==320,(len(main),len(ranks),len(abls),len(streams),len(caps),len(adapt),len(ses))
    return main
def transfer_archive():
    target=ROOT/'summary_transfer.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as out:
        for f in sorted(S.iterdir()):
            if f.is_file():out.write(f,f.name)
    parts=ROOT/'summary_parts';parts.mkdir(exist_ok=True)
    b=base64.b64encode(target.read_bytes()).decode()
    for i in range(0,len(b),48000):(parts/(str(i//48000).zfill(4)+'.txt')).write_text(b[i:i+48000])
    print('SUMMARY',len(b),math.ceil(len(b)/48000),hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    df=compute('--strict' in sys.argv);print(df.groupby(['dataset','model']).seed.nunique().unstack().to_string(),flush=True);transfer_archive()
