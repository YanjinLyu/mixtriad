# Replicating the MixTriad 1.1.2 main branch results

Use the commit containing this validation directory. The original v1.1.2 tag predates these experiments.

Run from the repository root in a fresh Linux x86-64 Python 3.12 environment. Only synthetic data are used. The browser demo is independent. The pinned list specifies the principal dependencies used in this run.

```bash
python -m pip install -r validation/requirements-linux-py312.txt
python -m pip install --no-deps .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mixtriad selfcheck
mixtriad run examples/misinfo_config.yaml --outdir fresh_demo
python validation/aggregate.py
```

In a clean checkout the last command only needs the saved split results. It rebuilds the summary, subset counts and alternative solutions in revision_runs/. To repeat training and timing:

```bash
python validation/run_splits.py
python validation/aggregate.py
python validation/recheck.py
```

The last command regenerates validation/recheck.csv. For the test suite install pytest and hypothesis, then run `python -m pytest tests -q`.

| Evidence | Files |
| --- | --- |
| Example model comparison, importance, calibration and solutions | [examples/demo_out](../examples/demo_out/) |
| Missing data, strings and label permutation (seed 42, 15 trials) | [recheck.csv](recheck.csv) |
| Repeated hold-outs (5, 10, 20) | [splits.csv](results/splits.csv), [summary.csv](results/summary.csv) |
| Exhaustive subsets of the 20 importance vectors | [sets.csv](results/sets.csv) |
| Sensitivity to adding visual realism | [alternative.csv](results/alternative.csv), [recipes](results/alternative/stage3_solution_intermediate_outcome.csv) |
| CPU benchmark runs | [benchmark.csv](results/benchmark.csv) |

The original seeds 42, 123, 456, 789 and 1024 precede seeds 2001–2015. Each split uses 80% for training, 15 Optuna trials with inner five-fold validation and 20 permutations of each original predictor on held-out cases. The summary reports sample standard deviations. The first 5, 10 and 20 splits retained the same four conditions. Among all 15,504 five-split subsets, 5,970 selected exactly those four and 9,314 also selected visual realism. Subsets overlap and reuse predictions. The alternative calculation adds visual realism to the four original conditions.

Each resource measurement covers one complete five-split run. The manuscript row records the original timing after the parallel workers exited. The main_recheck row records a separate run of the same pipeline with package version 1.1.2 and the pinned dependencies during concurrent verification. Elapsed times reflect the respective machine loads. Both runs used the updated preprocessing code. Elapsed time includes configuration loading through report writing, excluding interpreter startup and dependency installation. Peak RSS is process-wide. These are observations on one machine. CI checks and test counts are separate from the eight input scenarios.
