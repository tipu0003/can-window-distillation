"""Vector figures computed from the per-seed observations and the documented study design."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np,pandas as pd
T=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
D=['can','iot','unsw','hcrl']; names=['CICIoV2024','CICIoT2023','UNSW-NB15','HCRL']
colors={'adaptive':'#007D80','fixed':'#5869a6','teacher':'#ba632a','isolation':'#7d424d','identifier':'#242b36','attention':'#755196'}
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans','figure.facecolor':'white'})
def save(fig,k):
    fig.savefig(dest/(k+'.pdf'),bbox_inches='tight',pad_inches=.04);plt.close(fig)
def panel(ax,l,title):ax.set_title(l+'   '+title,loc='left',weight='bold',pad=6)
def fgrid(ax):ax.grid(axis='y',color='#dae0e2',linewidth=.65);ax.set_axisbelow(True)
def draw_design():
    f,ax=plt.subplots(figsize=(7.15,3.2));ax.set(xlim=(0,12),ylim=(0,5.2));ax.axis('off')
    def box(x,y,w,h,txt,fill,bold=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.10',facecolor=fill,edgecolor='#41616b',lw=.85))
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=8.8,weight='bold' if bold else 'normal',color='#18313c',linespacing=1.25)
    def arrow(x,y,X,Y):ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=10,color='#5e7884',lw=1))
    ax.text(.04,4.96,'Traffic modality',weight='bold');ax.text(4.24,4.96,'Benign-only fitting',weight='bold');ax.text(8.45,4.96,'Evaluation',weight='bold')
    box(.05,3.08,3.35,1.0,'IP traffic · 16 records\nCICIoT2023 and UNSW-NB15','#e5f2f1')
    box(.05,1.37,3.35,1.0,'Vehicle CAN · 64 frames\nCICIoV2024 and HCRL','#e5f2f1')
    box(4.22,3.12,3.30,1.14,'Teacher and compact student\nFixed or adaptive transfer','#e9edf6')
    box(4.22,1.15,3.30,1.11,'Independent calibration\nRank of benign scores','#e9edf6')
    box(8.40,3.57,3.41,.91,'Controlled mixtures\nRecord count and recall','#f5eee6')
    box(8.40,2.00,3.41,.91,'Recorded order\nWindow and event detection','#f5eee6')
    box(8.40,.45,3.41,.91,'Vehicle-to-vehicle transfer\nFrozen model and adaptation','#f5eee6')
    arrow(3.44,3.6,4.18,3.65);arrow(3.44,1.93,4.18,3.43);arrow(5.88,3.05,5.88,2.34)
    for y in [4.04,2.46,.91]:arrow(7.58,1.72,8.35,y)
    save(f,'fig_study_design')
draw_design()
t=pd.read_csv(T/'metrics.csv');t.condition=t.condition.astype(str)
fig,axes=plt.subplots(1,3,figsize=(7.4,2.75),sharey=True,layout='constrained')
for ax,dom,l in zip(axes,D,'abc'):
    q=t[(t.dataset==dom)&(t.condition!='native')];kvals=sorted(q.condition.astype(int).unique())
    for mod in ['adaptive','teacher','isolation']+(['identifier'] if dom=='can' else []):
        sub=q[q.model==mod].groupby('condition').recall.agg(['mean','std']).reindex([str(k) for k in kvals]);ax.plot(range(len(kvals)),sub['mean'],marker={'adaptive':'o','isolation':'s','teacher':'^','identifier':'x'}[mod],ms=3.8,color=colors[mod],label=mod.title(),lw=1.55)
    ax.set_xticks(range(len(kvals)),kvals);ax.set_ylim(-.04,1.04);ax.set_xlabel('Scenario records per block');fgrid(ax);panel(ax,l,names[D.index(dom)])
axes[0].set_ylabel('Recall');fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
save(fig,'fig_composition')
q=pd.read_csv(T/'segments.csv');ev=pd.read_csv(T/'events.csv');fig,axes=plt.subplots(1,2,figsize=(7.3,3),layout='constrained')
scens=['DoS_dataset.csv','Fuzzy_dataset.csv','gear_dataset.csv','RPM_dataset.csv'];labels=['DoS','Fuzzy','Gear','RPM']
ag=q.groupby(['scenario','seed'])[['tp','fp','tn','fn']].sum();ag['recall']=ag.tp/(ag.tp+ag.fn);ag['fpr']=ag.fp/(ag.fp+ag.tn)
for j,k in enumerate(['recall','fpr']):
    sub=ag[k].groupby(level=0).agg(['mean','std']).reindex(scens)
    axes[0].bar(np.arange(4)+(j-.5)*.38,sub['mean'],.36,label=['Recall','False-positive rate'][j],color=['#007d80','#b46b40'][j])
axes[0].set_xticks(range(4),labels);axes[0].set_ylabel('Fraction of windows');axes[0].set_ylim(0,1.09);axes[0].legend(frameon=False,fontsize=8);fgrid(axes[0]);panel(axes[0],'a','Native window decisions')
delays=[ev[(ev.scenario==sc)&(ev.hit==1)].delay_ms.clip(lower=.001).dropna() for sc in scens]
axes[1].boxplot(delays,showfliers=False,patch_artist=True,boxprops={'facecolor':'#d6e9e7','color':'#007d80'},medianprops={'color':'#1c343b'});axes[1].set_xticks(range(1,5),labels)
axes[1].set_yscale('log');axes[1].set_ylabel('Delay after detected onset (ms)');fgrid(axes[1]);panel(axes[1],'b','Detected episodes')
save(fig,'fig_native_events')
a=pd.read_csv(T/'transfer.csv');a.condition=a.condition.astype(str);fig,axes=plt.subplots(1,2,figsize=(7.3,2.85),sharey=True,layout='constrained')
for ax,src,dst,c,l in zip(axes,['can','hcrl'],['hcrl','can'],['native','64'],'ab'):
    v=a[(a.source==src)&(a.target==dst)&(a.condition==c)]
    cond=[(0,'source'),(0,'target'),(4,'target'),(19,'target'),(38,'target'),(96,'target'),(384,'target')]
    g=[v[(v.n==n)&(v.cal==cal)].f1 for n,cal in cond];xs=np.arange(len(g))
    ax.errorbar(xs,[j.mean() for j in g],[j.std() for j in g],fmt='o-',lw=1.4,ms=4,capsize=2,color=colors['adaptive'])
    ref=t[(t.dataset==dst)&(t.condition==c)&(t.model=='adaptive')].f1.mean()
    ax.axhline(ref,color='#a55d35',linestyle='--',lw=1.2,label='Target-only fit');ax.set_xticks(xs,['S','C','4','19','38','96','384']);ax.set_ylim(0,1.01);ax.set_xlabel('Target-normal fitting windows');ax.legend(frameon=False,fontsize=8,loc='lower right');fgrid(ax)
    panel(ax,l, names[D.index(src)]+' → '+names[D.index(dst)])
axes[0].set_ylabel('Macro-F1');save(fig,'fig_transfer')
fig,axs=plt.subplots(1,2,figsize=(7.3,3.0),layout='constrained');w=pd.read_csv(T/'controller.csv')
for dom,cl in zip(D,['#136d73','#a56334','#6b54a0','#475e77']):
    z=w[w.dataset==dom].groupby('view').weight.mean().reindex(['score','transport','graph','moment','rank']);axs[0].plot(np.arange(5),z,'o-',color=cl,lw=1.2,label=names[D.index(dom)],ms=3)
axs[0].axhline(.2,color='#777777',ls=':',lw=.8);axs[0].set_xticks(range(5),['Score','OT','Graph','Moment','Rank'],rotation=18);axs[0].set_ylabel('Mean learned weight');axs[0].legend(ncol=2,fontsize=7,frameon=False);panel(axs[0],'a','Transfer weights');fgrid(axs[0])
z=np.load(T/'measured_plan.npz');im=axs[1].imshow(z['coupling'],origin='lower',aspect='auto',cmap='viridis');axs[1].set(xlabel='Student position',ylabel='Teacher position');panel(axs[1],'b','Measured CAN coupling');fig.colorbar(im,ax=axs[1],label='Mass')
save(fig,'fig_s_controller')
fig,axs=plt.subplots(1,2,figsize=(7.3,3.1),layout='constrained');q=pd.read_csv(T/'sweep.csv')
for dom,cl in zip(D,['#136d73','#a56334','#6b54a0','#475e77']):
    z=q[q.dataset==dom].groupby('alpha').fpr.mean();axs[0].plot(z.index*100,100*z,'o-',ms=3,lw=1.3,color=cl,label=names[D.index(dom)])
axs[0].plot([0,10],[0,10],ls=':',color='grey');axs[0].set(xlabel='Nominal false-positive rate (%)',ylabel='Observed false-positive rate (%)');axs[0].legend(frameon=False,fontsize=7);panel(axs[0],'a','Calibration under source shift');fgrid(axs[0])
q=pd.read_csv(T/'rare.csv');g=q.groupby('seed').fp.mean();axs[1].barh(range(len(g)),g,color='#278488');axs[1].set_yticks(range(len(g)),g.index,fontsize=7);axs[1].set_xlabel('Mean false alerts per 4,000 windows');panel(axs[1],'b','Rare-event streams')
save(fig,'fig_s_calibration')
