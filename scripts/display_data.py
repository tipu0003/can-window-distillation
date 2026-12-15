"""Quantitative inputs to the article displays, derived from the archived run summaries."""
from pathlib import Path
import numpy as np
import pandas as pd

DATASETS = ['can', 'iot', 'unsw', 'hcrl']
NAMES = dict(zip(DATASETS, ['CICIoV2024', 'CICIoT2023', 'UNSW-NB15', 'HCRL']))
ENDPOINT = dict(zip(DATASETS, ['64', '16', '16', 'native']))
SCENES = ['DoS_dataset.csv', 'Fuzzy_dataset.csv', 'gear_dataset.csv', 'RPM_dataset.csv']
SCENE_LABELS = ['Denial of service', 'Fuzzing', 'Gear', 'RPM']
MODELS = ['absolute','pca','isolation','identifier','tcn','gru','attention','teacher','fixed','adaptive']
MODEL_NAMES = dict(zip(MODELS,['Absolute deviation','PCA residual','Isolation Forest','Identifier concentration','Causal convolution','Gated recurrent unit','Causal attention','Routed teacher','Fixed student','Adaptive student']))
MODEL_NAMES['compact'] = 'Compact student'

class Study:
    def __init__(self, directory):
        path = Path(directory)
        for table in ['metrics','pr','tests','rare','segments','events','sweep','readouts','transfer','scenarios','ablation','coupling','controller','routes','pair_margins','hardware','hardware_loss','captures','cluster_ci','training','independent_check']:
            data = pd.read_csv(path / (table+'.csv'),dtype={'condition':str})
            setattr(self,table,data)
        self.primary = self.select_primary(self.metrics)
        self.primary_readouts = self.select_primary(self.readouts.query("model == 'adaptive'"))
        self.plan = np.load(path/'measured_plan.npz',allow_pickle=False)
        # Event IDs recur across seeds. Each seed must score the same set of eligible events.
        key = ['scenario','segment','first','last']
        assert self.events.groupby(key).seed.nunique().eq(10).all()
        assert self.events[key].drop_duplicates().shape[0] == 57
        assert self.events.hit.astype(bool).equals(self.events.delay_ms.notna())
        assert np.isfinite(self.events.delay_ms.dropna()).all() and self.events.delay_ms.min() >= 0
        self.pairs = self.primary.query("model in ['fixed','adaptive']").pivot(index=['dataset','seed'],columns='model',values='f1')
        self.pairs['difference'] = self.pairs.adaptive - self.pairs.fixed
        assert np.allclose(self.tests.set_index('dataset').difference.reindex(DATASETS), self.pairs.difference.groupby('dataset').mean().reindex(DATASETS),atol=1e-9)
        assert self.rare[['tp','fn']].sum(axis=1).eq(4).all() and self.rare[['fp','tn']].sum(axis=1).eq(3996).all()
        check=self.primary.merge(self.independent_check,on=['dataset','model','seed'],suffixes=('_raw','_verified'))
        assert len(check)==120 and all(np.allclose(check[m+'_raw'],check[m+'_verified'],atol=1e-6) for m in ['f1','ap','auroc','threshold'])

    @staticmethod
    def select_primary(data):
        return data[data.condition.eq(data.dataset.map(ENDPOINT))].copy()

    def event_summary(self):
        rows=[]
        for name in SCENES+['All recordings']:
            e=self.events if name=='All recordings' else self.events[self.events.scenario.eq(name)]
            seg=self.segments if name=='All recordings' else self.segments[self.segments.scenario.eq(name)]
            for seed, ev in e.groupby('seed'):
                counts = seg[seg.seed.eq(seed)][['tp','fn','tn','fp']].sum()
                rows.append(dict(scenario=name,seed=seed,n=len(ev),hits=int(ev.hit.sum()),
                                 eligible_within_50_ms=(ev.delay_ms<=50).mean(),
                                 eligible_within_500_ms=(ev.delay_ms<=500).mean(),
                                 conditional_median_ms=ev.delay_ms.median(),
                                 positive_windows=counts.tp+counts.fn,
                                 window_recall=counts.tp/(counts.tp+counts.fn),
                                 benign_fpr=counts.fp/(counts.fp+counts.tn)))
        return pd.DataFrame(rows)

    def stages(self, source, target):
        q=self.transfer[(self.transfer.source==source)&(self.transfer.target==target)&(self.transfer.condition==ENDPOINT[target])]
        pieces=[]
        for i,(n,cal,label) in enumerate([(0,'source','Source threshold'),(0,'target','Target threshold')]+[(n,'target',str(n)+' target windows') for n in [4,19,38,96,384]]):
            chunk=q[(q.n==n)&(q.cal==cal)].copy()
            assert len(chunk)==10
            pieces.append(chunk.assign(index=i,stage=label))
        ref=self.primary[(self.primary.dataset==target)&(self.primary.model=='adaptive')].copy()
        pieces.append(ref.assign(index=7,stage='Target-only fit',source=source,target=target))
        return pd.concat(pieces,ignore_index=True)

    def export(self,path):
        dest=Path(path);dest.mkdir(parents=True,exist_ok=True)
        self.event_summary().to_csv(dest/'event_timing_by_seed.csv',index=False)
        self.pairs.reset_index().to_csv(dest/'paired_detection_by_seed.csv',index=False)
        pd.concat([self.stages('can','hcrl'),self.stages('hcrl','can')])[['source','target','stage','seed','tp','fp','tn','fn','f1','recall','fpr']].to_csv(dest/'vehicle_transfer_operating_points.csv',index=False)
        self.rare.groupby('seed')[['tp','fp','precision']].agg(['mean','min','max']).to_csv(dest/'rare_streams_by_seed.csv')
