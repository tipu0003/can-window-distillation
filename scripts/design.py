"""Partition source records and save an explicit row-level provenance for every analysis window."""
import hashlib,json,sys,re
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data'
def split_blocks(rows,length):
    return rows[:len(rows)//length*length].reshape(-1,length)
def choose(rows,n):
    if len(rows)<=n:return rows
    return rows[np.linspace(0,len(rows)-1,n,dtype=int)]
def median_scale(x):
    flat=x.reshape(-1,x.shape[-1]);median=np.median(flat,axis=0)
    q=np.percentile(flat,[25,75],axis=0);s=q[1]-q[0]
    return median,np.where(s>1e-6,s,1.)
def design(domain):
    out=ROOT/'evidence'/domain;out.mkdir(exist_ok=True)
    W=64 if domain=='can' else 16
    can_source=ROOT/'data'/'ciciov'
    files={}; frames={}; raw={}; roles={}; cases={}
    if domain=='can':
        sources=sorted(can_source.glob('decimal_*.csv')); benign='decimal_benign.csv'
    elif domain=='iot':
        sources=sorted(D.glob('iot_*.csv'));normalfiles=sorted(p.name for p in sources if 'Benign' in p.name)
        assert len(normalfiles)==4,normalfiles
    else:
        sources=sorted(D.glob('unsw_*.csv'))
    for path in sources:
        f=pd.read_csv(path,low_memory=False); f.columns=f.columns.str.strip()
        files[path.name]={'rows':len(f),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        frames[path.name]=f
    if domain=='can': features=['ID']+[f'DATA_{i}' for i in range(8)]
    elif domain=='unsw':
        sizes={len(f):n for n,f in frames.items()};assert set(sizes)=={175341,82332},sizes
        tr,te=sizes[175341],sizes[82332]
        features=[k for k in frames[tr] if k not in {'id','label','attack_cat','proto','state','service'} and pd.api.types.is_numeric_dtype(frames[tr][k])]
        assert len(features)>=30 and 'dur' in features
    else:
        sample=frames[normalfiles[0]]
        features=[k for k in sample if k.strip().lower() not in ('label','attack','class','timestamp','flow id','id','source ip','destination ip') and not k.lower().startswith('unnamed') and pd.api.types.is_numeric_dtype(sample[k])]
        assert len(features)>=30,features
    for n,f in frames.items():
        z=f[features].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64)
        raw[n]=z
    def recordrole(name,n,idx):roles[name]=(n,idx)
    if domain=='can':
        N=len(raw[benign]); cut1=N//2//W*W;cut2=(3*N//4)//W*W
        dev=split_blocks(np.arange(cut1),W)
        rng=np.random.default_rng(87321); ix=rng.permutation(len(dev))
        for role,selected in [('train',ix[:384]),('meta',ix[384:512])]: recordrole(role,benign,dev[np.sort(selected)])
        recordrole('cal',benign,choose(split_blocks(np.arange(cut1,cut2),W),256))
        recordrole('benign',benign,choose(split_blocks(np.arange(cut2,N),W),512))
        for n,z in raw.items():
            if n!=benign:cases[n.removeprefix('decimal_').removesuffix('.csv')]=(n,choose(split_blocks(np.arange(len(z)),W),96))
    elif domain=='iot':
        # Keep four distinct provider partitions and preregister the roles by filename.
        for role,n,cap in zip(['train','meta','cal','benign'],normalfiles,[384,128,256,512]):
            recordrole(role,n,choose(split_blocks(np.arange(len(raw[n])),W),cap))
        for n,z in raw.items():
            if n not in normalfiles and len(z)>=W:
                cases[n.removeprefix('iot_').replace('.pcap.csv','')]=(n,choose(split_blocks(np.arange(len(z)),W),48))
    else:
        # Label-filtered ordered cohorts can contain gaps in original row number.
        # The stored row indices explicitate every gap. Native mixed evaluation uses unfiltered test rows.
        nr=np.flatnonzero(frames[tr].label.to_numpy()==0); blocks=split_blocks(nr,W)
        ia,ib=int(.60*len(blocks)),int(.76*len(blocks))
        for role,array,cap in [('train',blocks[:ia],384),('meta',blocks[ia:ib],128),('cal',blocks[ib:],256)]:
            recordrole(role,tr,choose(array,cap))
        test=frames[te];recordrole('benign',te,choose(split_blocks(np.flatnonzero(test.label.to_numpy()==0),W),512))
        for cat,g in test[test.label==1].groupby('attack_cat'):
            idx=choose(split_blocks(g.index.to_numpy(),W),48)
            if len(idx): cases[str(cat)]=(te,idx)
    names=list(raw); fnum={n:i for i,n in enumerate(names)}
    xs={k:raw[n][idx] for k,(n,idx) in roles.items()}
    fill=np.nanmedian(np.where(np.isfinite(xs['train']),xs['train'],np.nan).reshape(-1,len(features)),axis=0)
    fill=np.nan_to_num(fill,nan=0.); clean=lambda a:np.where(np.isfinite(a),a,fill)
    median,scale=median_scale(clean(xs['train']))
    trans=lambda a:np.clip((clean(a)-median)/scale,-8,8).astype('float32')
    srcids=[]; rowids=[]; cols=[]; xt=[]
    def add(role,sc,k,na,ridx,nb=None,idxb=None,pos=None):
        x=raw[na][ridx].copy(); sources=np.full(W,fnum[na],dtype='int16'); rr=ridx.copy()
        if nb is not None:
            x[pos]=raw[nb][idxb];sources[pos]=fnum[nb];rr[pos]=idxb
        cols.append((len(cols),role,sc,k));srcids.append(sources);rowids.append(rr);xt.append(trans(x))
    for k in ('cal','benign'):
        na,idx=roles[k]
        for ids in idx:add(k,'benign',0,na,ids)
    mixes=[1,3,6] if W==64 else [1,2,4]
    rb=np.random.default_rng(725041);bgfile,bgs=roles['benign']; bgid=0
    for sc,(file,idx) in cases.items():
        for ids in idx:
            add('test',sc,W,file,ids);bg=bgs[bgid%len(bgs)];bgid+=1
            perm=rb.permutation(W)
            for k in mixes:add('test',sc,k,bgfile,bg,file,ids[:k],np.sort(perm[:k]))
    if domain=='unsw':
        for ids in split_blocks(np.arange(len(frames[te])),W):
            k=int(frames[te].label.to_numpy()[ids].sum());add('native','native',k,te,ids)
    meta=pd.DataFrame(cols,columns=['id','partition','scenario','k'])
    meta.to_csv(out/'windows.csv',index=False)
    np.savez_compressed(out/'design.npz',train=trans(xs['train']),meta=trans(xs['meta']),x=np.stack(xt))
    np.savez_compressed(out/'row_manifest.npz',test_source=np.stack(srcids),test_rows=np.stack(rowids),train_rows=roles['train'][1],meta_rows=roles['meta'][1])
    info=dict(domain=domain,length=W,features=features,source_index=names,files=files,train_file=roles['train'][0],meta_file=roles['meta'][0],cal_file=roles['cal'][0],benign_file=roles['benign'][0],counts={k:len(v) for k,v in xs.items()},scenario_counts={k:len(idx) for k,(_,idx) in cases.items()},fill=fill.tolist(),median=median.tolist(),scale=scale.tolist(),mixes=mixes)
    (out/'design.json').write_text(json.dumps(info,indent=2))
    print(domain,info['counts'],info['scenario_counts'],len(features),len(meta),flush=True)
if __name__=='__main__':design(sys.argv[1])
