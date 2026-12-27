"""Run from the repository root, using the installed package."""

import concurrent.futures
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from mixtriad import Pipeline, Schema, FsqcaSpec

cases = dict(
    clean={},
    continuous5={"creator_reach": 19},
    continuous10={"creator_reach": 39},
    category5={"topic_category": 19},
    outcome5={"engagement": 19},
    multiple5={"creator_reach": 19, "topic_category": 19, "engagement": 19},
    strings={},
    relabel={},
)


def run(name):
    cfg = yaml.safe_load(Path("examples/misinfo_config.yaml").read_text())
    df = pd.read_csv(cfg["data"])
    schema = Schema(**{k: cfg[k] for k in Schema.__annotations__})
    rng = np.random.default_rng(20261222)
    for k, n in cases[name].items():
        df.loc[rng.permutation(len(df))[:n], k] = np.nan
    if name == "strings":
        df.topic_category = "c" + df.topic_category.astype(str)
    if name == "relabel":
        df.topic_category = df.topic_category.map({1: 3, 2: 1, 3: 4, 4: 2})
    with tempfile.TemporaryDirectory() as path:
        p = Pipeline(df, schema, path)
        p.stage1_regression()
        z = p.stage2_boosting(seeds=(42,), n_trials=15)
        r = p.stage3_fsqca(FsqcaSpec(**cfg["fsqca"]))
        tt = r["truth_table"].table
        assert len(tt) and np.isfinite(tt[["raw_consistency", "PRI"]].values).all()
        assert not r["necessity"].isna().any().any()
        row = dict(
            case=name,
            retained=len(p.df),
            dropped=len(df) - len(p.df),
            rmse=z.metrics.iloc[-1].RMSE,
            selected="|".join(z.retained),
            truth_rows=len(tt),
            invalid=int(tt.raw_consistency.isna().sum()),
            recipes=len(r["solutions"]["intermediate"].recipes),
        )
        print(row, flush=True)
        return row


if __name__ == "__main__":
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        results = pd.DataFrame(list(pool.map(run, cases)))
    assert results.iloc[[0, 6, 7]].rmse.nunique() == 1
    results.to_csv("validation/recheck.csv", index=False)
