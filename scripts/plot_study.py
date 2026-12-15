"""Generate the article's quantitative figures from the archived measurements."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
from display_data import Study, DATASETS, NAMES, ENDPOINT, SCENES, SCENE_LABELS
from study_schematics import draw_all

INK='#162D3D'; MUT='#53656D'; TEAL='#087477'; BLUE='#305D93'; RUST='#A75318'; PURPLE='#724887'; GRID='#DCE3E3'
COLORS=[TEAL,BLUE,RUST,PURPLE]
SYMBOLS=['o','s','^','D']
W=454/72
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9.2,'axes.titlesize':10.5,
    'axes.labelcolor':INK,'axes.titlecolor':INK,'text.color':INK,'xtick.color':MUT,'ytick.color':MUT,
    'axes.edgecolor':'#93A3AB','axes.linewidth':.7,'axes.spines.right':False,'axes.spines.top':False,
    'xtick.labelsize':8.7,'ytick.labelsize':8.7,'xtick.major.width':.65,'ytick.major.width':.65,
    'legend.fontsize':8.6,'legend.frameon':False,'lines.linewidth':1.65,'lines.markersize':4,
    'axes.axisbelow':True,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})

def grid(ax,axis='y'):
    ax.grid(axis=axis,color=GRID,lw=.65)
def title(ax,letter,label):
    ax.set_title(letter+'   '+label,loc='left',weight='bold',pad=7)
def save(f,dest,name):
    f.canvas.draw()
    # Keep the figure at final print width. All axes, legends and tick strings live inside its page.
    renderer=f.canvas.get_renderer();page=f.bbox
    omitted=set()
    for ax in f.axes:
        for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            lo,hi=sorted(lim)
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not lo-1e-9 <= tick.get_loc() <= hi+1e-9:
                    omitted.update([tick.label1,tick.label2])
    for text in f.findobj(matplotlib.text.Text):
        if text in omitted:continue
        if not text.get_visible() or not text.get_text():continue
        box=text.get_window_extent(renderer)
        if box.width>0 and box.height>0:
            assert box.x0>=page.x0-1.2 and box.y0>=page.y0-1.2 and box.x1<=page.x1+1.2 and box.y1<=page.y1+1.2,(name,text.get_text(),box.bounds,page.bounds)
    f.savefig(dest/('fig_'+name+'.pdf'),metadata={'Creator':'Archived study measurements','CreationDate':None,'ModDate':None});plt.close(f)
def bottom_legend(f,handles,labels,ncol):
    f.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.008),ncol=ncol,
             handlelength=2,columnspacing=1.6,borderaxespad=0)
def roc_scale(ax):
    ax.set_ylim(-.035,1.045);ax.set_yticks([0,.25,.5,.75,1.0])
def precision_curves(s,dest):
    f,axes=plt.subplots(2,2,figsize=(W,4.6),sharex=True,sharey=True)
    f.subplots_adjust(left=.105,right=.969,bottom=.20,top=.935,wspace=.23,hspace=.46)
    handles=[]
    for ax,d,l in zip(axes.flat,DATASETS,'abcd'):
        q=s.pr[s.pr.dataset==d]
        for m,c,ls,zorder in [('fixed',PURPLE,'--',4),('adaptive',TEAL,'-',3),('isolation',RUST,'-.',2)]:
            v=q[q.model==m].groupby('recall').interp_precision.mean()
            art=ax.plot(v.index,v.values,color=c,ls=ls,zorder=zorder,lw=1.7)[0]
            if d==DATASETS[0]:handles.append(art)
        row=s.primary[(s.primary.dataset==d)&(s.primary.model=='adaptive')].iloc[0]
        prev=(row.tp+row.fn)/(row.tp+row.fn+row.fp+row.tn)
        base=ax.axhline(prev,color=MUT,ls=':',lw=1.05)
        if d==DATASETS[0]:handles.append(base)
        title(ax,l,NAMES[d]);roc_scale(ax);ax.set_xlim(-.01,1.01);ax.set_xticks([0,.25,.5,.75,1]);grid(ax)
    for ax in axes[:,0]:ax.set_ylabel('Precision')
    for ax in axes[1]:ax.set_xlabel('Recall')
    bottom_legend(f,handles,['Fixed student','Adaptive student','Isolation Forest','Prevalence'],4);save(f,dest,'precision')
def pairs(s,dest):
    f,ax=plt.subplots(figsize=(W,2.73));f.subplots_adjust(left=.22,right=.978,bottom=.275,top=.95)
    for i,d in enumerate(DATASETS):
        a=s.pairs.xs(d).sort_index().difference*100
        # Stagger coincident observations vertically. The separation has no numerical meaning.
        y=np.arange(len(a))*.038-.171+i
        ax.scatter(a,y,s=22,edgecolor=BLUE,facecolor='white',lw=1,zorder=3)
        ax.scatter(a.mean(),i,s=45,marker='D',c=RUST,edgecolor='white',lw=.6,zorder=4)
        ax.hlines(i,a.min(),a.max(),color='#A7B7C0',lw=.7,zorder=2)
    ax.axvline(0,color=INK,lw=.9,ls='--');ax.set_yticks(range(4),[NAMES[d] for d in DATASETS]);ax.invert_yaxis()
    ax.set_xlabel('Adaptive minus fixed macro-F1 (percentage points)');grid(ax,'x')
    bottom_legend(f,[Line2D([],[],ls='',marker='o',mfc='white',mec=BLUE),Line2D([],[],ls='',marker='D',c=RUST)],['One paired seed','Mean over ten seeds'],2)
    save(f,dest,'pairs')
def mixture(s,dest):
    f,axes=plt.subplots(1,3,figsize=(W,2.83),sharey=True)
    f.subplots_adjust(left=.09,right=.988,bottom=.29,top=.85,wspace=.24);handles=[]
    for ax,d,l in zip(axes,DATASETS[:3],'abc'):
        counts=[1,3,6,64] if d=='can' else [1,2,4,16]
        for m,c,mark,ls in [('adaptive',TEAL,'o','-'),('teacher',BLUE,'^','--'),('isolation',RUST,'s','-.'),('identifier',INK,'x',':')]:
            v=s.metrics[(s.metrics.dataset==d)&(s.metrics.model==m)].groupby('condition').recall.mean()
            if not len(v):continue
            art=ax.plot(range(4),v.reindex(list(map(str,counts))),color=c,marker=mark,ls=ls,ms=4.0,mfc='white')[0]
            if d=='can':handles.append(art)
        ax.set_xticks(range(4),list(map(str,counts)));ax.set_xlim(-.14,3.14);roc_scale(ax);title(ax,l,NAMES[d]);grid(ax)
        ax.set_xlabel('Scenario records')
    axes[0].set_ylabel('Recall')
    bottom_legend(f,handles,['Adaptive student','Teacher','Isolation Forest','Identifier rule'],4);save(f,dest,'mixture')
def event_recovery(s,dest):
    f,ax=plt.subplots(figsize=(W,3.16));f.subplots_adjust(left=.12,right=.952,bottom=.255,top=.94);handles=[]
    q=s.events
    limit=10**np.ceil(np.log10(q.delay_ms.max()))
    for sc,label,c,style in zip(SCENES,SCENE_LABELS,COLORS,['-','--','-.',':']):
        data=q[q.scenario==sc];times=np.sort(data.delay_ms.dropna())
        xs=np.unique(np.r_[1,times[times>=1],limit])
        frac=np.searchsorted(times,xs,side='right')/len(data)
        handles.extend(ax.step(xs,frac,where='post',color=c,label=label,ls=style,lw=1.9))
    ax.set_xscale('log');ax.set_xlim(1,limit)
    ticks=[10**j for j in range(int(np.log10(limit))+1)]
    ax.set_xticks(ticks,[f'{k:,}' for k in ticks]);ax.xaxis.set_minor_formatter(NullFormatter())
    roc_scale(ax);grid(ax)
    for val in [50,500]:ax.axvline(val,color='#8F9CA0',lw=.85,ls='--',zorder=0)
    ax.set_xlabel('Time since the first flagged frame (ms, log scale)');ax.set_ylabel('Fraction of eligible events')
    bottom_legend(f,handles,SCENE_LABELS,4);save(f,dest,'event_recovery')
def calibration(s,dest):
    f,(a,b)=plt.subplots(1,2,figsize=(W,3.16));f.subplots_adjust(left=.106,right=.974,bottom=.25,top=.86,wspace=.54);handles=[]
    for d,c,m in zip(DATASETS,COLORS,SYMBOLS):
        q=s.sweep[s.sweep.dataset==d].groupby('alpha').fpr.mean()*100
        art=a.plot(q.index*100,q,color=c,marker=m,ms=4,mfc='white')[0];handles.append(art)
    a.plot([0,10],[0,10],c=MUT,ls=':',lw=1.);a.set_xlim(-.2,10.6);a.set_ylim(bottom=-.4);a.set_xticks([0,2.5,5,7.5,10])
    title(a,'a','Threshold calibration');a.set_xlabel('Nominal alert rate (%)');a.set_ylabel('Observed benign alerts (%)');grid(a)
    q=s.rare.groupby(['fp','tp']).size().rename('replicates').reset_index()
    for n,c in [(0,BLUE),(1,RUST)]:
        v=q[q.tp==n];b.scatter(v.fp,v.tp,s=12+4*v.replicates,marker=['o','D'][n],alpha=.8,color=c,edgecolor='white',lw=.6,zorder=3)
    b.set_yticks([0,1,2,3,4]);b.set_ylim(-.35,4.25);b.set_xlim(0,103);b.set_xticks([0,25,50,75,100])
    b.set_xlabel('False alerts per stream');b.set_ylabel('Events detected out of four');title(b,'b','Rare-event streams');grid(b)
    b.text(.96,.87,'120 evaluations',transform=b.transAxes,ha='right',fontsize=9,color=INK)
    bottom_legend(f,handles,[NAMES[d] for d in DATASETS],4);save(f,dest,'calibration')
def weights(s,dest):
    f,(a,b)=plt.subplots(1,2,figsize=(W,3.35),gridspec_kw={'width_ratios':[1.12,1]})
    f.subplots_adjust(left=.135,right=.93,bottom=.235,top=.86,wspace=.52);handles=[]
    views=['score','transport','graph','moment','rank']
    for i,(d,c,m) in enumerate(zip(DATASETS,COLORS,SYMBOLS)):
        q=s.controller[s.controller.dataset==d].groupby('view').weight.mean().reindex(views)
        art=a.scatter(q,np.arange(5)+(i-1.5)*.108,c=c,s=23,marker=m,zorder=3);handles.append(art)
    a.axvline(.2,ls='--',c=MUT,lw=1)
    a.set_yticks(range(5),['Score','Transport','Graph','Moments','Ordering']);a.invert_yaxis()
    a.set_xlim(.14,.235);a.set_xticks([.15,.175,.2,.225],['0.15','0.175','0.20','0.225']);a.set_xlabel('Mean transfer weight');grid(a,'x');title(a,'a','Controller weights')
    # Cost uses student position for the second index. Show teacher positions on y.
    im=b.imshow(np.log10(s.plan['coupling']),vmin=-9,vmax=-2,origin='lower',extent=(.5,64.5,.5,64.5),cmap='viridis',aspect='equal',interpolation='nearest')
    b.set_xlabel('Student position');b.set_ylabel('Teacher position')
    b.set_xticks([1,32,64]);b.set_yticks([1,32,64]);title(b,'b','Observed transport')
    cb=f.colorbar(im,ax=b,orientation='horizontal',fraction=.12,pad=.27,aspect=27)
    cb.set_ticks([-8,-6,-4,-2]);cb.set_label('Log₁₀ transport mass',fontsize=8.7,labelpad=1)
    bottom_legend(f,handles,[NAMES[d] for d in DATASETS],4);save(f,dest,'weights')
def transfer(s,dest):
    f,axes=plt.subplots(1,2,figsize=(W,3.0),sharey=True);f.subplots_adjust(left=.107,right=.975,bottom=.27,top=.84,wspace=.24);handles=[]
    for i,(src,dst) in enumerate([('can','hcrl'),('hcrl','can')]):
        ax=axes[i];q=s.stages(src,dst)
        for measure,c,m,ls in [('recall',TEAL,'o','-'),('fpr',RUST,'s','--')]:
            v=q.groupby('index')[measure].mean()*100
            a=ax.plot(range(7),v.iloc[:7],color=c,marker=m,ls=ls,mfc='white',ms=4.1)[0]
            ax.scatter([7],[v.iloc[7]],marker=m,c=c,s=22,zorder=4)
            if i==0:handles.append(a)
        ax.axvline(6.5,lw=.7,ls=':',color=MUT);ax.set_xticks(range(8),['S','C','4','19','38','96','384','T'],fontsize=8.4)
        ax.set_ylim(-3,104);ax.set_xlabel('Target fitting budget or reference');grid(ax);title(ax,'ab'[i],NAMES[src]+' → '+NAMES[dst])
    axes[0].set_ylabel('Windows (%)');bottom_legend(f,handles,['Recall on positive windows','False-positive rate on benign windows'],2);save(f,dest,'vehicle_transfer')
def directions(s,dest):
    f,(a,b)=plt.subplots(1,2,figsize=(W,3.05),sharey=True);f.subplots_adjust(left=.208,right=.97,bottom=.265,top=.86,wspace=.13);handles=[]
    for ax,l,v,ttl in [(a,'a','auroc','Score ranking'),(b,'b','f1','Thresholded decisions')]:
        for j,(k,c,m) in enumerate(zip(['upper','distance','reconstruction'],[BLUE,TEAL,RUST],['s','o','^'])):
            sub=s.primary_readouts[s.primary_readouts.readout==k].groupby('dataset')[v].agg(['mean','min','max']).reindex(DATASETS)
            y=np.arange(4)+(j-1)*.18
            ax.hlines(y,sub['min'],sub['max'],color=c,lw=1.05)
            art=ax.scatter(sub['mean'],y,marker=m,s=21,color=c,edgecolor='white',lw=.4,zorder=3)
            if ax is a:handles.append(art)
        ax.set_yticks(range(4),[NAMES[d] for d in DATASETS]);ax.set_xlim(-.025,1.035);ax.set_xticks([0,.25,.5,.75,1]);ax.set_xlabel('AUROC' if v=='auroc' else 'Macro-F1');grid(ax,'x');title(ax,l,ttl)
    a.invert_yaxis();bottom_legend(f,handles,['Upper tail','Distance from benign median','Reconstruction error'],3);save(f,dest,'readouts')
def runtime(s,dest):
    f,(a,b)=plt.subplots(1,2,figsize=(W,3.35),sharey=True);f.subplots_adjust(left=.255,right=.971,bottom=.235,top=.86,wspace=.23);handles=[]
    order=['teacher','adaptive','compact','tcn','gru','attention'];labels=['Routed teacher','Adaptive student','Compact student','Causal conv.','GRU','Causal attention']
    for ax,key,titletext,l in [(a,'median_ms','Single window','a'),(b,'throughput','Batch of 32','b')]:
        q=s.hardware.pivot(index='model',columns='device',values=key).reindex(order);y=np.arange(len(order))
        for i,row in enumerate(q.itertuples()):ax.hlines(i,min(row.cpu,row.cuda),max(row.cpu,row.cuda),color='#A1ADB3',lw=1.25)
        for device,c,mark in [('cpu',BLUE,'s'),('cuda',TEAL,'o')]:
            art=ax.scatter(q[device],y,color=c,marker=mark,s=32,edgecolor='white',lw=.5,zorder=3)
            if ax is a:handles.append(art)
        ax.set_xscale('log');ax.xaxis.set_minor_formatter(NullFormatter());ax.set_yticks(y,labels);grid(ax,'x');title(ax,l,titletext)
    a.invert_yaxis();a.set_xlabel('Median latency (ms)');b.set_xlabel('Throughput (windows/s)')
    a.set_xticks([.5,1,5,20],['0.5','1','5','20']);b.set_xticks([1500,5000,20000,50000],['1.5k','5k','20k','50k'])
    bottom_legend(f,handles,['CPU, one thread','GPU, RTX A1000'],2);save(f,dest,'runtime')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('summaries',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--derived',type=Path);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);s=Study(args.summaries);draw_all(args.output)
    if args.derived:s.export(args.derived)
    for fn in [precision_curves,pairs,mixture,event_recovery,calibration,weights,transfer,directions,runtime]:
        fn(s,args.output)
if __name__=='__main__':main()
