import pandas as pd
import numpy as np
import itertools
import collections
import os
from mixtriad import Pipeline, Schema, FsqcaSpec
import yaml

root = "revision_runs/"
cfg = yaml.safe_load(open("examples/misinfo_config.yaml"))
df = pd.read_csv("" + cfg["data"])
s = Schema(**{k: cfg[k] for k in Schema.__annotations__})
spec = FsqcaSpec(**cfg["fsqca"])
seeds = [42, 123, 456, 789, 1024] + list(range(2001, 2016))
os.makedirs(root, exist_ok=True)
if all(os.path.isfile(root + str(seed) + ".csv") for seed in seeds):
    d = pd.concat([pd.read_csv(root + str(seed) + ".csv") for seed in seeds], ignore_index=True)
else:
    d = pd.read_csv("validation/results/splits.csv")
assert d.seed.tolist() == seeds
d.to_csv(root + "splits.csv", index=False)
cols = [c for c in s.antecedents if c not in s.categorical]
out = []
counts = []
for n in [5, 10, 20]:
    sub = d.head(n)
    m = sub[cols].mean().round(4).sort_values(ascending=False)
    i = 2 + np.argmax(-np.diff(m.values)[2:])
    cutoff = (m.iloc[i] + m.iloc[i + 1]) / 2
    keep = m[m > cutoff].index.tolist()
    row = {"n": n, "conditions": "|".join(keep), "threshold": cutoff}
    for k in ["RMSE", "MAE", "R2"]:
        row[k] = sub[k].mean()
        row[k + "_sd"] = sub[k].std()
    p = Pipeline(df, s, root + "qca" + str(n))
    for neg in [False, True]:
        spec.negate_outcome = neg
        sol = p.stage3_fsqca(spec, keep)["solutions"]["intermediate"]
        prefix = "low" if neg else "high"
        row[prefix + "_cons"] = sol.solution_consistency
        row[prefix + "_cov"] = sol.solution_coverage
        row[prefix + "_paths"] = len(sol.recipes)
    out.append(row)
    combos = itertools.combinations(range(20), n)
    count = collections.Counter()
    while True:
        ids = list(itertools.islice(combos, 2000))
        if not ids:
            break
        x = np.array(d[cols])[ids].mean(axis=1).round(4)
        a = np.sort(x)[:, ::-1]
        ii = 2 + np.argmax(-np.diff(a, axis=1)[:, 2:], axis=1)
        jj = np.arange(len(ids))
        cut = (a[jj, ii] + a[jj, ii + 1]) / 2
        code = (x > cut[:, None]) @ (2 ** np.arange(len(cols)))
        count.update(code.tolist())
    for k, num in count.most_common():
        names = [v for j, v in enumerate(cols) if k & (1 << j)]
        counts.append(
            dict(
                n=n,
                variables="|".join(names),
                num=num,
                total=sum(count.values()),
                share=num / sum(count.values()),
            )
        )
pd.DataFrame(out).to_csv(root + "summary.csv", index=False)
pd.DataFrame(counts).to_csv(root + "sets.csv", index=False)
for v in ["RMSE", "MAE", "R2"]:
    assert (
        round(out[0][v], 3)
        == pd.read_csv("examples/demo_out/stage2_model_comparison.csv").iloc[-1][v]
    )
spec.negate_outcome = False
conditions = [
    "creator_reach",
    "account_topic_focus",
    "emotional_intensity",
    "video_duration",
    "visual_realism",
]
z = Pipeline(df, s, root + "alternative").stage3_fsqca(spec, conditions)["solutions"][
    "intermediate"
]
pd.DataFrame(
    [dict(paths=len(z.recipes), consistency=z.solution_consistency, coverage=z.solution_coverage)]
).to_csv(root + "alternative.csv", index=False)
