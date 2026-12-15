"""Article display definitions. Each quantitative table uses the measured study inputs."""
import json
from pathlib import Path
from math import ceil
import numpy as np
from display_data import DATASETS,NAMES,MODEL_NAMES,MODELS,SCENES,SCENE_LABELS

FIGURES = {
'cohorts': ("Benign source partitions and evaluation cohorts.", "Continuous strips indicate successive roles in a single source. Gaps distinguish separate files or provider partitions. The CICIoV2024 development pool assigns disjoint windows to fitting and controller validation. Cal. denotes calibration and V denotes validation. Strip lengths are schematic. Each dataset supplies its own model and alert threshold."),
'windows': ("Controlled record placement and native event time.", "Panel a illustrates three recorded scenario frames in a 64-frame benign background. Panel b illustrates an eligible event that spans neighbouring windows. Each tick below the windows represents a flagged frame. The delay runs from the first flag to the end of the first alerting window that overlaps the event. Both panels illustrate definitions."),
'architecture': ("Routed teacher and sequential student.", "The teacher projects each record to 64 features and executes all three experts. A record-specific router retains the two largest weights. The student preserves the record grid through causal convolutions, two diagonal recurrences and a residual multilayer perceptron (MLP). Both heads average nonnegative position scores over the window of length $W$. Training also uses reconstruction and moment heads."),
'controller_design': ("Adaptive weighting during student training.", "Each view contributes an adapter gradient. Its cosine with the self-supervision gradient enters a shared controller together with four window or training descriptors. The controller learns from masked reconstruction and moment loss on separate benign validation windows after a virtual adapter step. The student update treats the five weights as fixed. KL denotes Kullback--Leibler divergence."),
'transfer_design': ("Source and target information in vehicle-to-vehicle transfer.", "Both transfer directions retain source scaling until the target-only reference fit. Target calibration uses 256 benign windows separate from all adapter fits. Positive budgets update only the input projection. The target-only fit uses the target vehicle for the entire model and for calibration."),
'precision': ("Precision across recall levels on four primary test cohorts.", "For each seed and model, the curve uses the largest observed precision at or above each of 21 recall levels. Lines join the mean values over ten fits. Dotted lines give the positive fraction of each cohort. Dashed and solid student curves nearly coincide at several operating points. These displays summarize score ranking over thresholds. Average precision uses the full observed scores in Supplementary Table~S3."),
'pairs': ("Paired effect of adaptive weighting.", "Each circle shows one seed's adaptive-minus-fixed change in macro-F1 on matched test windows. Vertical offsets separate observations with equal changes. Diamonds mark the ten-seed means. The vertical line marks equal performance. The units are percentage points."),
'mixture': ("Window sensitivity as the number of scenario records increases.", "The 64-frame CAN and 16-record IP blocks use the same measured scenario segments at each occupancy. Horizontal positions denote the four tested counts and are equally spaced for legibility. Points average sensitivity across the ten seeds for fitted models. The identifier rule is deterministic and uses the two CAN inputs only. HCRL retains its recorded mixtures and does not enter this experiment."),
'event_recovery': ("Time to the first alert on recorded vehicle events.", "The step height at each time is the fraction of all eligible event--seed pairs detected by that time. Missed events remain in the denominator. Each seed scores the same 16 denial-of-service, 19 fuzzing, 13 gear and 9 RPM episodes. Time runs from the first flagged frame to the first alerting block end. Vertical guides mark 50 and 500~ms. The curves describe these recordings."),
'calibration': ("Calibration and alert burden at low prevalence.", "Panel a gives the seed-mean false-positive rate at five nominal calibration levels. The dotted diagonal marks equal nominal and observed rates. Panel b shows observed pairs of false alerts and detected events from ten CICIoV2024 students and twelve placements of four events in 4,000 windows. Larger symbols represent more evaluations at the same coordinate. The replicates share one benign background."),
'weights': ("Learned weights and one measured transport plan.", "Each point in panel a averages a view weight over active controller updates and ten seeds in one dataset. The vertical line marks the fixed weight of 0.2. Panel b gives a saved $64\\times64$ plan for CICIoV2024, seed 2026 and window index 256. Colour encodes the base-ten logarithm of transported mass. Marginal errors across fits appear in Supplementary Table~S9."),
'vehicle_transfer': ("Recall and benign false-positive rate across vehicle-transfer budgets.", "S uses the unchanged source threshold. C recalibrates on 256 target-normal windows without a weight update. Numerical labels give the number of target-normal windows for fitting the adapter. T marks an independently trained target-only reference. Each point averages ten seeds. The source threshold, local threshold and weight updates have distinct effects."),
'readouts': ("Score ranking and threshold decisions from the same student.", "The upper tail uses the trained scalar score directly. The two-sided readout uses its absolute distance from the benign validation median. The third readout uses mean absolute reconstruction error. Each has an independent benign calibration threshold. Symbols mark means and horizontal lines span the ten seed values. The readouts share the same model weights and test observations."),
'runtime': ("Single-window latency and batched throughput on the workstation.", "Each pair links the one-thread CPU and RTX A1000 FP32 paths for one fitted graph. Latency uses the median of five blocks of 80 batch-one calls. Throughput uses five blocks of 30 batch-32 calls. GPU calls include device synchronization. Both horizontal axes use a logarithmic scale. GRU denotes gated recurrent unit.")
}
# Main numbering in the submission assembly follows first citation in its article.
JOURNAL_F=['architecture','mixture','event_recovery','vehicle_transfer']
TABLE_ORDER=['sources','architecture_table','protocol','primary','paired','scenarios','events','burden','components','adaptation','payload','runtime_table']
JOURNAL_T=['sources','primary','paired','components']

def ms(x,n=3):
    x=np.asarray(x,dtype=float)
    return f'${x.mean():.{n}f}\\pm{x.std(ddof=1):.{n}f}$'
def change(x):
    return f'${np.mean(x):+.2f}\\pm{np.std(x,ddof=1):.2f}$'
def tables(s,path):
    out={}
    def add(k,title,legend,cols,rows,align=None):
        assert len(cols)==len(rows[0]) and all(len(row)==len(cols) for row in rows)
        out[k]=dict(title=title,legend=legend,columns=cols,rows=rows,align=align or 'l'+'c'*(len(cols)-1))
    pro=json.loads((Path(path)/'protocol.json').read_text())
    rows=[]
    for d in DATASETS:
        p=pro[d];q=s.primary[(s.primary.dataset==d)&(s.primary.model=='adaptive')].iloc[0]
        rows.append([NAMES[d],len(p['files']),f"{sum(x['rows'] for x in p['files'].values()):,}",len(p['features']),p['length'],f'{int(q.tp+q.fn):,}',f'{int(q.fp+q.tn):,}'])
    add('sources','Traffic sources and primary evaluation windows.','Input rows count complete retained records, including the bounded CICIoT2023 file prefixes. Positive and benign counts refer to the primary evaluation windows. Only HCRL uses native frame flags for this endpoint.',['Dataset','Files','Input rows','Fields','$W$','Positive','Benign'],rows)
    add('architecture_table','Teacher and student sequence representations.','Widths refer to hidden features. State sizes give the two diagonal recurrences. The compact capacity intervention uses the nine-channel CAN representation. The projection to an eight-node affinity matrix supplies an auxiliary student head during training.', ['Network','Hidden width','State sizes','Conv. dilations','Graph operation'],[
        ['Routed teacher','64','24, 24','1, 2, 4','8 nodes, top 3 per row'],['Student',r'$24\to32$','8, 12','1, 2','Auxiliary affinity head'],['Compact student',r'$10\to12$','4, 6','1, 2','Auxiliary affinity head']])
    add('protocol','Training and calibration budgets.','The first three rows use independent benign windows per dataset. A seed identifies a paired teacher, equal-weight student and adaptive student. The reference forecasting models use the same number of optimizer updates.', ['Operation','Observations or updates','Fixed setting'],[
        ['Model fitting','384 benign windows','20 epochs, 12 batches of 32'],
        ['Controller validation','128 benign windows','32 per virtual update'],
        ['Score calibration','256 benign windows',r'251st order statistic at $\alpha=0.025$'],
        ['Paired replication','10 seeds','2026--2035'],
        ['Teacher and student','240 updates per fit','AdamW, norm limit 1'],
        ['Adaptive weighting','192 of 240 updates','Equal weights in epochs 1--4'],
        ['Transfer adapter','64 updates per budget','4, 19, 38, 96 or 384 windows']], 'lll')
    rows=[]
    for m in MODELS:
        row=[MODEL_NAMES[m]]
        for d in DATASETS:
            a=s.primary[(s.primary.model==m)&(s.primary.dataset==d)].f1
            row.append('---' if len(a)==0 else f'{a.mean():.3f}' if m in ['pca','absolute','identifier'] else ms(a))
        rows.append(row)
    add('primary','Macro-F1 across the four primary cohorts.','Each fitted model contributes the mean and sample standard deviation over ten seeds. Absolute deviation, PCA and identifier concentration are deterministic. The identifier rule applies to CAN messages. The IP and CICIoV2024 cohorts contain pure scenario windows. HCRL retains its native mixture.', ['Detector']+[NAMES[d] for d in DATASETS],rows)
    rows=[]
    for d in DATASETS:
        a=s.tests[s.tests.dataset==d].iloc[0];p=s.pairs.xs(d).difference
        rows.append([NAMES[d],f'${a.difference:+.5f}$',f'{p.std():.5f}',f'{a.positive}/{a.negative}/{a.ties}',f'{a.w:g}',f'{a.p:.3f}',f'{a.p_holm:.3f}'])
    add('paired','Ten-seed paired comparisons of adaptive and fixed weighting.','Changes use adaptive minus fixed macro-F1. SD is the sample standard deviation of the paired changes. Sign counts give positive, negative and tied differences. The exact two-sided signed-rank test omits zeros. Holm adjustment covers the four primary comparisons.', ['Dataset','Mean change','SD','Signs (+/--/0)','$W$','Exact $p$','Holm $p$'],rows)
    can=s.scenarios[s.scenarios.dataset=='can'];rows=[]
    for key,lab in [('DoS','Denial of service'),('spoofing-GAS','Gas'),('spoofing-RPM','RPM'),('spoofing-SPEED','Speed'),('spoofing-STEERING_WHEEL','Steering')]:
        q=can[can.scenario==key];rows.append([lab]+[ms(100*q[q.k==k].recall,1) for k in [1,3,6,64]])
    add('scenarios','Adaptive-student recall by vehicle scenario and frame count.','Entries are percentages, mean $\\pm$ sample SD across ten seeds. Each cell uses 96 positive windows from one CICIoV2024 scenario. The 64-frame column uses the pure window. The three mixtures retain the same scenario source and the same pool of benign backgrounds.', ['Recorded scenario','1 frame','3 frames','6 frames','64 frames'],rows)
    ev=s.event_summary();rows=[]
    for scen,lab in list(zip(SCENES,SCENE_LABELS))+[('All recordings','All recordings')]:
        a=ev[ev.scenario==scen];rows.append([lab,int(a.n.iloc[0]),ms(a.hits,1),ms(a.eligible_within_50_ms*100,1),ms(a.eligible_within_500_ms*100,1)])
    add('events','Detection by elapsed time among complete HCRL events.','The two deadline columns give the percentage of all eligible events detected by the deadline. Misses remain in the denominator. Entries summarize ten paired training seeds, which reuse the same recorded episodes.', ['Recording','Eligible','Detected','By 50 ms (\\%)','By 500 ms (\\%)'],rows)
    rare=s.rare;perseed=rare.groupby('seed')[['tp','fp','precision']].mean();rows=[]
    for label,obs,per in [('Detected events (of 4)',rare.tp,perseed.tp),('False alerts (of 3,996)',rare.fp,perseed.fp),('Alert precision (\\%)',100*rare.precision,100*perseed.precision)]:
        rows.append([label,f'{obs.mean():.3f}',f'{obs.median():.2f}',f'{obs.min():.2f}--{obs.max():.2f}',f'{per.min():.2f}--{per.max():.2f}'])
    add('burden','Alert burden in streams with four positive windows among 4,000.','The 120 evaluations cross ten model fits with twelve insertion placements on one shared benign background. Precision averages the positive-alert fraction within each evaluation. The last column gives the range of the ten seed means after averaging over placements.', ['Quantity','Mean','Median','Stream range','Seed-mean range'],rows)
    interventions=['drop_score','drop_transport','drop_graph','drop_moment','drop_rank','no_pairs','compact','compact_fixed','no_local','no_state','no_graph']
    labels=['Without score transfer','Without transport transfer','Without graph transfer','Without moment transfer','Without student ordering','Without either ordering loss','Compact adaptive student','Compact fixed student','Teacher without local branch','Teacher without recurrent branch','Teacher without graph branch']
    rows=[]
    for key,lab in [('adaptive','Full adaptive student')]+list(zip(interventions,labels)):
        q=s.metrics[(s.metrics.dataset=='can')&(s.metrics.model=='adaptive')] if key=='adaptive' else s.ablation[s.ablation.model==key]
        rows.append([lab,ms(q[q.condition=='64'].f1),ms(q[q.condition=='6'].recall),ms(q[q.condition=='64'].fpr)])
    add('components','Component and capacity interventions on CICIoV2024.','Each condition uses ten paired seeds. The five single-view omissions renormalize the remaining weights. The joint condition removes both ordering losses. Compact students have 2,510 parameters. The last three rows score separately refitted teachers. FPR uses the same benign test cohort as pure-window macro-F1.', ['Condition','Pure macro-F1','Six-frame recall','Benign FPR'],rows)
    rows=[]
    for src,dst in [('can','hcrl'),('hcrl','can')]:
        q=s.stages(src,dst);direction=NAMES[src]+r' $\to$ '+NAMES[dst]
        for i,(x,y,lab) in enumerate([(0,1,'Local threshold'),(1,6,'Full adapter fit'),(6,7,'Target-only fit')]):
            first=q[q['index']==x].set_index('seed');last=q[q['index']==y].set_index('seed')
            rows.append([direction if i==0 else '',lab,change((last.f1-first.f1)*100),change((last.recall-first.recall)*100),change((last.fpr-first.fpr)*100)])
    add('adaptation','Paired changes across vehicle-transfer stages.','Entries give percentage-point changes, mean $\\pm$ SD over ten seeds. The local-threshold row changes only the cutoff. The full-adapter row compares fitting on 384 target-normal windows with threshold-only calibration. The target-only row compares a model trained on the target with the adapted source model.', ['Direction','Stage change','$\\Delta$ macro-F1','$\\Delta$ recall','$\\Delta$ FPR'],rows)
    rows=[]
    for d in ['can','hcrl']:
        q=s.hardware_loss[(s.hardware_loss.dataset==d)&(s.hardware_loss.model=='adaptive')];base=q[q.lost==0].set_index('seed')
        for k in [1,4]:
            lost=q[q.lost==k].set_index('seed');rows.append([NAMES[d] if k==1 else '',str(k),change((lost.recall-base.recall)*100),change((lost.fpr-base.fpr)*100),change((lost.f1-base.f1)*100)])
    add('payload','Paired effects of payload-channel loss on the adaptive student.','The recorded first byte or first four bytes take their training medians. The clean threshold stays fixed. Entries give percentage-point changes from the clean input, mean $\\pm$ SD across ten paired fits. Supplementary Table~S8 gives absolute levels for both the student and teacher.', ['Dataset','Bytes held fixed','$\\Delta$ recall','$\\Delta$ benign FPR','$\\Delta$ macro-F1'],rows)
    rows=[]
    for m in ['teacher','adaptive','compact','tcn','gru','attention']:
        q=s.hardware[s.hardware.model==m].set_index('device');cpu=q.loc['cpu'];gpu=q.loc['cuda']
        rows.append([MODEL_NAMES[m],f'{cpu.median_ms:.2f}',f'{cpu.p95_ms:.2f}',f'{gpu.median_ms:.2f}',f'{gpu.p95_ms:.2f}',f'{gpu.throughput:,.0f}'])
    add('runtime_table','CPU and GPU measurements at matched FP32 precision.','Median and 95th-percentile latency use single windows already resident on the device. The last column gives GPU windows per second at batch 32. The CPU path uses one thread. Each model--device pair has 400 batch-one timing calls and 150 batch-32 calls.', ['Model','CPU med.','CPU P95','GPU med.','GPU P95','GPU rate'],rows)
    assert list(out)==TABLE_ORDER
    return out
