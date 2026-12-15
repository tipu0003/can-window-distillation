"""Read published timestamped CAN captures and retain block- and frame-level provenance."""
from pathlib import Path
import numpy as np,pandas as pd
import hashlib,json,zipfile,re
from concurrent.futures import ThreadPoolExecutor
from design import ROOT,choose,split_blocks,median_scale
D=ROOT/'data'; E=ROOT/'evidence'/'hcrl';E.mkdir(exist_ok=True)
archive=D/'hcrl_provider.zip'; W=64; SEG=32768
normal='normal_run_data/normal_run_data.txt'; scenarios=['DoS_dataset.csv','Fuzzy_dataset.csv','gear_dataset.csv','RPM_dataset.csv']
def parse(name):
    with zipfile.ZipFile(archive) as z:
        with z.open(name) as f:
            h=hashlib.sha256();lines=0;last=b''
            while chunk:=f.read(4<<20):
                lines+=chunk.count(b'\n');h.update(chunk);last=chunk[-1:]
            lines+=int(bool(last) and last!=b'\n')
        if name==normal:
            groups=split_blocks(np.arange(lines),W);idx=np.linspace(0,len(groups)-1,1280,dtype=int); spans=groups[idx,0]
        else:
            spans=np.linspace(0,(lines-SEG)//W,8,dtype=int)*W
        total_per=W if name==normal else SEG
        dates=[];labels=[];frames=[]; starts=[]; segids=[]
        with z.open(name) as r:
            for s,beg in enumerate(spans):
                # ZipExtFile is forward-only here, so skip the gap exactly once.
                if s==0: prev=0
                for _ in range(int(beg)-prev):r.readline()
                for j in range(total_per):
                    line=r.readline().strip()
                    if name==normal:
                        a=line.split()
                        if not a:raise ValueError('blank line in selected normal records')
                        ts=float(a[1]);ident=int(a[3],16);dlc=int(a[6]);payload=a[7:7+dlc];flag=False
                    else:
                        a=line.split(b',');ts=float(a[0]);ident=int(a[1],16);dlc=int(a[2])
                        payload=a[3:3+dlc];flag=a[-1]==b'T';assert a[-1] in (b'R',b'T') and len(a)>=4+dlc
                    assert len(payload)==dlc and dlc<=8
                    dates.append(ts);labels.append(flag);frames.append([ident]+[int(t,16) for t in payload]+[0]*(8-dlc))
                prev=int(beg)+total_per
                starts.extend(range(int(beg),prev,W));segids.extend([s]*(total_per//W))
        return name,dict(values=np.array(frames,dtype='float32').reshape(-1,W,9),times=np.array(dates).reshape(-1,W),flags=np.array(labels).reshape(-1,W),start=np.array(starts),segment=np.array(segids),total=lines,sha256=h.hexdigest())
def main():
    with ThreadPoolExecutor(4) as pool:raw=dict(pool.map(parse,[normal]+scenarios))
    n=raw[normal]; ix=np.arange(len(n['start']))
    tr,mt,cal,hold=ix[:384],ix[384:512],ix[512:768],ix[768:1280]
    med,sc=median_scale(n['values'][tr]); trans=lambda x:np.clip((x-med)/sc,-8,8).astype('float32')
    rows=[];xs=[];sources=[];starts=[];lab=[];times=[];episodes=[]
    names=[normal]+scenarios
    def add(case,indices,partition):
        o=raw[case]; sid=names.index(case)
        for j in indices:
            rid=len(rows);ts=o['times'][j];flags=o['flags'][j];k=int(flags.sum())
            # Small reversals in logger timestamps are retained and counted.
            rows.append((rid,partition,case,k,int(o['segment'][j]),int(o['start'][j]),ts[0],ts[-1]))
            xs.append(o['values'][j]);sources.append(sid);starts.append(o['start'][j]);lab.append(flags);times.append(ts)
    add(normal,cal,'cal');add(normal,hold,'benign')
    for name in scenarios:add(name,np.arange(len(raw[name]['start'])),'native')
    df=pd.DataFrame(rows,columns=['id','partition','scenario','k','segment','source_row','start_s','end_s'])
    df.to_csv(E/'windows.csv',index=False,float_format='%.6f')
    fl=np.stack(lab);tm=np.stack(times)
    for (case,sg),g in df[df.partition=='native'].groupby(['scenario','segment'],sort=False):
        ids=g.id.to_numpy();selected=np.flatnonzero(fl[ids].ravel());t=tm[ids].ravel()
        if not len(selected):continue
        events=np.split(selected,np.flatnonzero(np.diff(t[selected])>1)+1)
        for event in events:
            first,last=int(event[0]),int(event[-1]); censored=(t[first]-t[0]<1 or t[-1]-t[last]<1)
            episodes.append((case,sg,int(ids[first//W]),int(ids[last//W]),t[first],t[last],bool(censored)))
    pd.DataFrame(episodes,columns=['scenario','segment','first_window','last_window','first_s','last_s','censored']).to_csv(E/'events.csv',index=False,float_format='%.6f')
    np.savez_compressed(E/'frame_labels.npz',flag=fl,timestamp=tm)
    np.savez_compressed(E/'raw_windows.npz',train=n['values'][tr],meta=n['values'][mt],x=np.stack(xs))
    np.savez_compressed(E/'design.npz',train=trans(n['values'][tr]),meta=trans(n['values'][mt]),x=trans(np.stack(xs)))
    np.savez_compressed(E/'row_manifest.npz',window_sources=np.array(sources),window_starts=np.array(starts),train_starts=n['start'][tr],meta_starts=n['start'][mt])
    meta=dict(domain='hcrl',length=W,features=['ID']+[f'DATA_{i}' for i in range(8)],source_index=names,files={k:dict(rows=v['total'],sha256=v['sha256']) for k,v in raw.items()},train_file=normal,meta_file=normal,cal_file=normal,benign_file=normal,counts={'train':len(tr),'meta':len(mt),'cal':len(cal),'benign':len(hold)},median=med.tolist(),scale=sc.tolist(),archive_sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),scenario_counts={k:len(v['start']) for k,v in raw.items() if k!=normal},segment_length=SEG,source_url=(D/'hcrl_url.txt').read_text())
    (E/'design.json').write_text(json.dumps(meta,indent=2))
    print('HCRL',df.groupby('partition').size().to_dict(),'events incl censored',len(episodes),'positive windows',int(np.sum(df.k>0)),flush=True)
if __name__=='__main__':main()
