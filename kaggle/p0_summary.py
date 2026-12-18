"""Run from kaggle/ to summarize P0 CSVs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

root = Path("experiments/p0_results")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
with (root/"summary.csv").open("w") as out:
    w = csv.writer(out)
    w.writerow(["checkpoint","view","metric","q25","median","q75","frac_negative","cv"])
    for tag in ["best","last"]:
        data = list(csv.DictReader((root/f"{tag}_diagnostics.csv").open()))
        assert len(data)==100
        for view in ["all","clean","weak","strong","mixed"]:
            rows = [r for r in data if view=="all" or r["view"]==view]
            def col(key):
                return np.array([float(r[key]) for r in rows])
            for key in rows[0]:
                if key in ["batch","view"]:
                    continue
                a = col(key)
                assert np.isfinite(a).all()
                w.writerow([tag,view,key,*np.quantile(a,[.25,.5,.75]),(a<0).mean(),
                            a.std()/abs(a.mean()) if a.mean() else ""])
            if view=="all":
                axes[0].hist(col("raw_max_ratio"),bins=15,label=tag,alpha=.6)
                axes[1].hist(col("fc_cos_bc_task"),bins=15,label=tag,alpha=.6)
                print(tag,col("raw_max_ratio").max(),col("fc_cos_bc_l2").min(),
                      (col("fc_cos_bc_task")<0).mean(),np.median(col("overlap")))
            if view=="mixed":
                for k in ["l2","shuffled","centered","adaptive","teacher","shrink"]:
                    norm=np.median(col("fc_norm_"+k))
                    if norm < 1e-8:
                        continue
                    weights = [np.median(col("fc_norm_bc"))/norm] + [
                        min(100,r*np.median(col("fc_norm_task"))/norm) for r in [.01,.05,.1]]
                    print(tag,k,*np.round(weights,5))
for ax,title in zip(axes,["Largest eigenvalue / ridge","BC vs task gradient cosine (FC)"]):
    ax.set_title(title)
    ax.set_ylabel("Batches")
    ax.legend()
fig.tight_layout()
fig.savefig(root/"spectrum_gradient.png",dpi=150)
