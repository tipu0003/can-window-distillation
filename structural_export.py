"""Collect the two compact students and three teacher-route controls."""
import json
import numpy as np,pandas as pd
from run import OUT,ROOT
if __name__=="__main__":
    exp=ROOT/"evidence_export"
    arrays={}
    for mode in ["small","small_fixed","nolocal","nostate","nograph"]:
        vals=[]
        for seed in range(2026,2036):
            dest=OUT/f"s{seed}_{mode}"
            assert (dest/"complete.json").exists()
            n="student" if mode.startswith("small") else "teacher"
            df=pd.read_csv(dest/f"{n}_scores.csv.gz")
            sc=df.score.to_numpy(dtype=np.float32);assert np.all(df.alert==(sc>np.float32(df.threshold.iloc[0])))
            vals.append(sc)
        arrays[mode]=np.stack(vals)
    np.savez_compressed(exp/"structural_scores.npz",**arrays)
    (exp/"small_model.json").write_bytes((OUT/"s2026_small"/"complete.json").read_bytes())
