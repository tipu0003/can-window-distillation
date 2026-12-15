"""Single-window and throughput measurements on the local workstation, with long-block board telemetry."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import json,platform,subprocess,time,threading,ctypes,statistics
from pathlib import Path
import numpy as np,pandas as pd,torch,psutil
from learn import ROOT,a
from native_baselines import Forecast
from interventions import SmallStudent
def board_reader():
    try:
        lib=ctypes.WinDLL('nvml.dll');handle=ctypes.c_void_p()
        assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(handle))==0
        def sample():
            w=ctypes.c_uint()
            if lib.nvmlDeviceGetPowerUsage(handle,ctypes.byref(w)):return np.nan
            return w.value/1000.
        return sample
    except (AttributeError,OSError,AssertionError):
        return lambda:np.nan
class Network(torch.nn.Module):
    def __init__(self,m,forecast=False):super().__init__();self.m=m;self.f=forecast
    def forward(self,x):return (self.m(x[:,:-1])-x[:,1:]).abs().mean((1,2)) if self.f else self.m(x)['score']
def main():
    root=ROOT/'runs';out=ROOT/'evidence'/'workstation';out.mkdir(exist_ok=True)
    # Avoid overlap with this study's training, adaptation, or GPU reference fits.
    while True:
        r=sum((p/'done.json').exists() for p in (root/'interventions').glob('*/*'))
        if r>=110 and all((root/'references_hcrl'/str(i)/'done.json').exists() for i in range(2026,2036)) and all((root/t/str(i)/'done.json').exists() for t in ['transfer_can_hcrl','transfer_hcrl_can'] for i in range(2026,2036)) and all((root/t/str(i)/'diagnostic'/'complete.json').exists() for t in ['can','iot','unsw','hcrl'] for i in range(2026,2036)):break
        time.sleep(10)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
    seed='2026';source=root/'can'/seed;ref=root/'references_can'/seed
    with np.load(ROOT/'evidence'/'can'/'design.npz') as z:xx=torch.from_numpy(z['x'])
    device_meta=dict(platform=platform.platform(),processor=platform.processor(),threads=1,cores=psutil.cpu_count(logical=False),logical=psutil.cpu_count(),ram=psutil.virtual_memory().total,torch=torch.__version__,cuda=torch.version.cuda,background_cpu_pct=psutil.cpu_percent(interval=1),gpu=torch.cuda.get_device_name(),nvidia_smi=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total,power.limit,pstate,clocks.current.sm','--format=csv'],capture_output=True,text=True).stdout)
    (out/'device.json').write_text(json.dumps(device_meta,indent=2))
    nets={}
    for k,file,model in [('teacher',source/'teacher.pt',a.GRMSSSMTeacher(9)),('adaptive',source/'adaptive.pt',a.MicroSSMStudent(9)),('compact',root/'interventions'/'compact'/seed/'adaptive.pt',SmallStudent(9))]+[(m,ref/(m+'.pt'),Forecast(9,m)) for m in ['tcn','gru','attention']]:
        state=torch.load(file,map_location='cpu',weights_only=True);model.load_state_dict(state.get('student',state));nets[k]=Network(model,k in ['tcn','gru','attention']).eval()
    sensors=board_reader();timing=[];events=[];energy=[];tele=[];check={};mem=[]
    for device in ['cpu','cuda']:
        for k,model in nets.items():
            model.to(device); sync=torch.cuda.synchronize if device=='cuda' else lambda:None
            with torch.inference_mode():
                check[k+'_'+device]=torch.cat([model(b.to(device)).cpu() for b in xx.split(64)]).numpy()
                for size in [1,32]:
                    probe=xx[256:256+size].to(device)
                    for _ in range(32):model(probe)
                    sync()
                    if device=='cuda':
                        baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                    for repeat in range(5):
                        for j in range(80 if size==1 else 30):
                            start=time.perf_counter_ns();model(probe);sync()
                            timing.append((device,k,size,repeat,j,(time.perf_counter_ns()-start)/1e6))
                    if device=='cuda':mem.append((k,size,baseline,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_allocated()-baseline))
                probe=xx[256:257].to(device)
                try:
                    activities=[torch.profiler.ProfilerActivity.CPU]+([torch.profiler.ProfilerActivity.CUDA] if device=='cuda' else [])
                    with torch.profiler.profile(activities=activities) as prof:
                        for _ in range(12):model(probe)
                        sync()
                    for ev in prof.key_averages():events.append((device,k,ev.key,ev.count,ev.self_cpu_time_total,getattr(ev,'self_device_time_total',0)))
                except Exception as err:(out/('profile_error_'+device+'_'+k+'.txt')).write_text(str(err))
                if device=='cuda' and np.isfinite(sensors()):
                    probe=xx[256:288].to(device)
                    for rep in range(3):
                        idle=[]
                        for _ in range(16):idle.append(sensors());time.sleep(.25)
                        for j,v in enumerate(idle):tele.append((k,rep,'idle',j*.25,v))
                        for _ in range(50):model(probe)
                        sync()
                        stop=threading.Event();reads=[];beg=time.perf_counter()
                        def sample():
                            while not stop.is_set():
                                reads.append((time.perf_counter()-beg,sensors()));stop.wait(.2)
                        th=threading.Thread(target=sample);th.start();n=0
                        while time.perf_counter()-beg<6:
                            for _ in range(8):model(probe)
                            sync();n+=8*len(probe)
                        elapsed=time.perf_counter()-beg;stop.set();th.join()
                        vals=np.array(reads);watts=np.interp([0.,elapsed],vals[:,0],vals[:,1])
                        ts=np.r_[0.,vals[:,0],elapsed];pw=np.r_[watts[0],vals[:,1],watts[1]];joule=float(np.trapezoid(pw,ts))
                        for t,v in reads:tele.append((k,rep,'active',t,v))
                        energy.append((k,rep,n,elapsed,np.mean(idle),joule/n*1000,(joule-np.mean(idle)*elapsed)/n*1000))
            print('PROFILE',device,k,flush=True)
            model.to('cpu')
    pd.DataFrame(timing,columns=['device','model','batch','repeat','iteration','ms']).to_csv(out/'latency.csv.gz',index=False)
    pd.DataFrame(events,columns=['device','model','operator','calls','self_cpu_us','self_device_us']).to_csv(out/'operator_events.csv.gz',index=False)
    pd.DataFrame(mem,columns=['model','batch','baseline_bytes','peak_bytes','extra_bytes']).to_csv(out/'gpu_allocator.csv',index=False)
    pd.DataFrame(energy,columns=['model','repeat','windows','seconds','idle_w','gross_mj','idle_subtracted_mj']).to_csv(out/'energy.csv',index=False)
    pd.DataFrame(tele,columns=['model','repeat','phase','seconds','watts']).to_csv(out/'power_trace.csv.gz',index=False)
    np.savez_compressed(out/'precision_check.npz',**check)
    (out/'complete.json').write_text(json.dumps({'models':list(nets),'energy_blocks':len(energy)}))
if __name__=='__main__':main()
