import pandas as pd
import yaml
import time
import resource
import os
from mixtriad import Pipeline, Schema, FsqcaSpec, boosting as b, __version__
import concurrent.futures

assert __version__ == "1.1.2" and b._HAS_XGB and b._HAS_OPTUNA


def run(seed):
    start = time.perf_counter()
    cfg = yaml.safe_load(open("examples/misinfo_config.yaml"))
    df = pd.read_csv("" + cfg["data"])
    s = Schema(**{k: cfg[k] for k in Schema.__annotations__})
    spec = FsqcaSpec(**cfg["fsqca"])
    if seed == 0:
        Pipeline(df, s, "revision_runs/full").run_all(spec, n_trials=15)
        print(
            "elapsed",
            time.perf_counter() - start,
            "peak MiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            flush=True,
        )
        return
    orig = b.permutation_importance
    results = []

    def record(m, X, y, **kw):
        pi = orig(m, X, y, **kw)
        pred = m.predict(X)
        results.append(
            dict(
                seed=seed,
                RMSE=b.mean_squared_error(y, pred) ** 0.5,
                MAE=b.mean_absolute_error(y, pred),
                R2=b.r2_score(y, pred),
                **dict(zip(X.columns, pi.importances_mean)),
            )
        )
        return pi

    b.permutation_importance = record
    try:
        z = b.run_boosting(df, s, seeds=(seed,), n_trials=15)
    finally:
        b.permutation_importance = orig
    results[0]["selected"] = "|".join(z.retained)
    pd.DataFrame(results).to_csv("revision_runs/" + str(seed) + ".csv", index=False)
    print(seed, flush=True)


if __name__ == "__main__":
    os.makedirs("revision_runs", exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        list(pool.map(run, list(b.DEFAULT_SEEDS) + list(range(2001, 2016))))
    run(0)
