"""Matched benign-only training, with independent moment supervision and a meta-validation step."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import sys, json,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call
import aegis_kd_reference_implementation as a
ROOT=Path(__file__).resolve().parents[1]
def self_loss(o,x,mask):
    rec=F.smooth_l1_loss(o['recon'],x,reduction='none').mean(-1)
    nll=.5*((x-o['mu']).square()*torch.exp(-o['logvar'])+o['logvar']).mean((1,2))
    return (rec*mask).sum(1)/mask.sum(1).clamp_min(1)+.15*nll
def terms(t,s,c,selection):
    score=F.kl_div(s['token_score'].log_softmax(-1),t['token_score'].softmax(-1),reduction='none').sum(-1)
    ht=F.normalize(t['h'][...,:s['h'].size(-1)],dim=-1);hs=F.normalize(s['h'],dim=-1)
    cost=torch.cdist(ht,hs).square()
    # Entropic plan is frozen in the transport gradient (envelope derivative of regularized OT).
    with torch.no_grad(): plan=a.sinkhorn_transport(cost,.05,20)
    ot=(cost*plan).sum((1,2));graph=(s['adj']-t['adj']).square().mean((1,2))
    moment=(s['mu']-t['mu']).abs().mean((1,2))+(s['logvar']-t['logvar']).abs().mean((1,2))
    rank=F.relu(.2-c['score']+s['score'])
    return torch.stack([score,ot,graph,moment,rank],1)
class SmallStudent(a.MicroSSMStudent):
    def __init__(self,input_dim):
        nn.Module.__init__(self)
        m=10; w=12
        self.adapter=nn.Linear(input_dim,m);self.norm0=a.RMSNorm(m)
        self.stem=a.DepthwiseCausalConv(m,5,1);self.block1=a.DiagonalSSMBlock(m,4)
        self.block2=a.DepthwiseCausalConv(m,5,2);self.up=nn.Linear(m,w)
        self.block3=a.DiagonalSSMBlock(w,6)
        self.block4=nn.Sequential(a.RMSNorm(w),nn.Linear(w,w),nn.GELU(),a.RMSNorm(w))
        self.recon=nn.Linear(w,input_dim);self.mu_head=nn.Linear(w,input_dim);self.logvar_head=nn.Linear(w,input_dim)
        self.score_head=nn.Sequential(nn.Linear(w,8),nn.GELU(),nn.Linear(8,1));self.topology_head=nn.Linear(w,64)


MODES=["drop_score","drop_transport","drop_graph","drop_moment","drop_rank","no_pairs","compact","compact_fixed","no_local","no_state","no_graph"]

def fit(spec):
    variant,seed,epochs=spec
    domain='can'
    torch.set_num_threads(1);torch.set_num_interop_threads(1) if not getattr(fit,'threads',False) else None
    fit.threads=True
    torch.use_deterministic_algorithms(True)
    d=ROOT/'evidence'/domain;out=ROOT/'runs'/'interventions'/variant/str(seed);out.mkdir(exist_ok=True,parents=True)
    if (out/'done.json').is_file():return
    with np.load(d/'design.npz') as z:
        tr,mx,xx=[torch.from_numpy(z[k]) for k in ('train','meta','x')]
    trsz,w,dim=tr.shape
    torch.manual_seed(seed);teacher=a.GRMSSSMTeacher(dim);lr=.0005
    opt=torch.optim.AdamW(teacher.parameters(),lr=lr,weight_decay=1e-4)
    records=[];active_logs=[];ck={}
    def batches(ep):return torch.randperm(trsz,generator=torch.Generator().manual_seed(101*seed+ep)).split(32)
    def pair(x,gen):
        donor=x.roll(1,0);c=x.clone();cut=max(1,dim//2);c[:,:,cut:]=donor[:,:,cut:]
        return c
    def mask_for(x,i):
        return torch.rand(x.shape[:2],generator=torch.Generator().manual_seed(i))<.15
    route_labels=['no_local','no_state','no_graph']
    train_teacher=variant in route_labels+['no_pairs']
    if variant in route_labels:
        penalty=torch.zeros(3);penalty[route_labels.index(variant)]=-1e5
        teacher.router.register_forward_hook(lambda mod,inputs,logits:logits+penalty)
    if not train_teacher:
        teacher.load_state_dict(torch.load(ROOT/'runs'/'can'/str(seed)/'teacher.pt',weights_only=True))
    for ep in range(epochs if train_teacher else 0):
        timer=time.perf_counter();losses=[]
        for bi,ix in enumerate(batches(ep)):
            x=tr[ix];mask=mask_for(x,seed*2511+ep*64+bi)
            t=teacher(x); corrupted=teacher(x.masked_fill(mask[:,:,None],0));tc=teacher(pair(x,None))
            bal=(t['router'].mean((0,1))-1/3).square().sum()
            l=self_loss(corrupted,x,mask).mean()+.3*F.smooth_l1_loss(t['next'][:,:-1],x[:,1:])+.2*a.contrastive_normal_loss(t['h'])+(.0 if variant=='no_pairs' else .25)*F.relu(.2-tc['score']+t['score']).mean()+.05*bal
            opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(teacher.parameters(),1);opt.step();losses.append(l.item())
        records.append(('teacher',ep+1,np.mean(losses),time.perf_counter()-timer))
    teacher.eval()
    if train_teacher:torch.save(teacher.state_dict(),out/'teacher.pt')
    def evaluate(model):
        model.eval()
        with torch.inference_mode():return torch.cat([model(t)['score'] for t in xx.split(96)]).numpy()
    ck['teacher']=evaluate(teacher)
    if variant in route_labels:
        np.savez_compressed(out/'scores.npz',teacher=ck['teacher'])
        pd.DataFrame(records,columns=['model','epoch','loss','seconds']).to_csv(out/'training.csv',index=False)
        (out/'done.json').write_text(json.dumps({'seed':seed,'variant':variant,'epochs':epochs}));print('CONTROL',variant,seed,flush=True);return
    labels=['score','transport','graph','moment','rank']
    active=torch.tensor([variant!='drop_'+n and not (variant=='no_pairs' and n=='rank') for n in labels])
    for mode in [('fixed' if variant=='compact_fixed' else 'adaptive')]:
        torch.manual_seed(seed+10000);stu=(SmallStudent if variant.startswith('compact') else a.MicroSSMStudent)(dim);ctl=a.MARDC()
        so=torch.optim.AdamW(stu.parameters(),lr=.0003,weight_decay=.0001);co=torch.optim.AdamW(ctl.parameters(),lr=.0001,weight_decay=.00001)
        for ep in range(epochs):
            timer=time.perf_counter();losses=[];stu.train()
            for bi,ix in enumerate(batches(ep)):
                x=tr[ix];c=pair(x,None);mask=mask_for(x,seed*2511+ep*64+bi)
                masked=x.masked_fill(mask[:,:,None],0);hidden=[]
                hook=stu.adapter.register_forward_hook(lambda m,i,o:hidden.append(o))
                sn=stu(x);sc=stu(c);sm=stu(masked);hook.remove()
                with torch.no_grad():t=teacher(x)
                sl=self_loss(sm,x,mask);tt=terms(t,sn,sc,None)
                if ep<4 or mode=='fixed': weights=(active.float()/active.sum()).expand(len(x),-1)
                else:
                    def grads(v):
                        der=torch.autograd.grad(v.sum(),hidden,retain_graph=True,allow_unused=True)
                        g=x.new_zeros(len(x),stu.adapter.out_features,dim)
                        for dz,inp in zip(der,(x,c,masked)):
                            if dz is not None:g+=torch.einsum('bth,btd->bhd',dz.detach(),inp)
                        return g.flatten(1)
                    g0=grads(sl);gv=torch.stack([grads(tt[:,k]) for k in range(5)],1)
                    cos=F.cosine_similarity(g0[:,None,:],gv,dim=-1)
                    rel=1-t['logvar'].mean((1,2)).sigmoid();dis=(t['score']-sn['score'].detach()).abs()
                    err=sl.detach();md=err.median();hard=((err-md)/((err-md).abs().median()+1e-6)).sigmoid()
                    ins=torch.stack([rel[:,None].expand_as(cos),dis[:,None].expand_as(cos),hard[:,None].expand_as(cos),torch.full_like(cos,(ep+1)/epochs),cos],-1)
                    weights=ctl.net(ins).diagonal(dim1=1,dim2=2).masked_fill(~active[None,:],-torch.inf).softmax(-1)
                    step=(g0+(weights[:,:,None]*gv).sum(1)).mean(0).reshape_as(stu.adapter.weight)
                    virt=stu.adapter.weight.detach()-.0003*step
                    gid=torch.Generator().manual_seed(seed*2201+ep*64+bi)
                    valid=mx[torch.randperm(len(mx),generator=gid)[:32]]
                    vm=mask_for(valid,seed*1993+ep*64+bi)
                    vout=functional_call(stu,{'adapter.weight':virt},(valid.masked_fill(vm[:,:,None],0),))
                    outer=self_loss(vout,valid,vm).mean();co.zero_grad()
                    for par,gg in zip(ctl.parameters(),torch.autograd.grad(outer,tuple(ctl.parameters()))):par.grad=gg
                    co.step()
                    active_logs.append(np.column_stack((np.full(len(ix),ep+1),np.full(len(ix),bi),ix.numpy(),weights.detach().numpy(),cos.numpy())).astype('float32'))
                l=(sl+(weights.detach()*tt).sum(1)).mean();so.zero_grad();l.backward();nn.utils.clip_grad_norm_(stu.parameters(),1);so.step();losses.append(l.item())
            records.append((mode,ep+1,np.mean(losses),time.perf_counter()-timer))
        torch.save({'student':stu.state_dict(),'controller':ctl.state_dict()},out/(mode+'.pt'));ck['student']=evaluate(stu)
    assert all(np.isfinite(s).all() for s in ck.values())
    np.savez_compressed(out/'scores.npz',**ck);np.savez_compressed(out/'controller.npz',values=np.concatenate(active_logs) if active_logs else np.empty((0,13)))
    pd.DataFrame(records,columns=['model','epoch','loss','seconds']).to_csv(out/'training.csv',index=False)
    (out/'done.json').write_text(json.dumps({'domain':domain,'variant':variant,'seed':seed,'epochs':epochs,'teacher_parameters':sum(p.numel() for p in teacher.parameters()),'student_parameters':sum(p.numel() for p in stu.parameters()),'torch':torch.__version__}))
    print('COMPLETE',domain,seed,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=9);ap.add_argument('--modes',nargs='+',default=MODES);args=ap.parse_args()
    # Launch each intervention only after the identical full-training teacher is available.
    queue=[(mode,seed,20) for seed in range(2026,2036) for mode in args.modes]
    import time
    with ProcessPoolExecutor(args.workers) as pool:
        pending=[]
        for mode,seed,epochs in queue:
            while not (ROOT/'runs'/'can'/str(seed)/'done.json').is_file():time.sleep(4)
            pending.append(pool.submit(fit,(mode,seed,epochs)))
        for future in pending:future.result()
