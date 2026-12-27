# MixTriad

**MixTriad 1.1.2 (main branch update)** · [Replication data and scripts](validation/README.md) · [Input handling](docs/input_handling.md) · [中文说明](START_CN.md)

For reproducibility, cite the exact commit of this update. The original v1.1.2 tag and its archive predate these changes.

The new preprocessing and category mapping features apply to Python. The browser companion is unchanged.

[![CI](https://github.com/YanjinLyu/mixtriad/actions/workflows/ci.yml/badge.svg)](https://github.com/YanjinLyu/mixtriad/actions/workflows/ci.yml)
Previous archive · [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22029183.svg)](https://doi.org/10.5281/zenodo.22029183)

**Three-stage mixed-methods triangulation for observational social-media research:
parametric regression → Bayesian-optimised gradient boosting → fuzzy-set QCA (fsQCA), in one reproducible Python pipeline.**

MixTriad packages a complete "net-effects + predictive-importance + configurational"
evidence chain into a single, scriptable workflow. It was developed for studying the
virality of AI-generated misinformation short videos, but nothing in the pipeline is
tied to that domain: any tabular dataset with a continuous or count outcome and a
moderate number of theorised antecedents (technology adoption, policy diffusion,
health behaviour, crowdfunding success, ...) can be analysed with the same three
commands.

## Reproduce the paper's example

Use a clean Python 3.12 environment on Linux x86-64 and run these commands from the repository root. Dependency versions affect the tuned model, even with fixed seeds.

```bash
python -m pip install -r validation/requirements-linux-py312.txt
python -m pip install --no-deps .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mixtriad run examples/misinfo_config.yaml --outdir fresh_demo
```

Compare the tuned model in `fresh_demo/stage2_model_comparison.csv` with the reference values (RMSE 0.899, MAE 0.723, R² 0.812). See [validation](validation/README.md) for the additional experiments.

## Why

- Researchers increasingly triangulate regression, machine-learning importance, and
  QCA in the same paper, yet today this requires juggling three ecosystems
  (R/Stata → Python → the standalone fsQCA GUI) with manual, error-prone hand-offs.
- MixTriad
  provides direct calibration, necessity analysis, truth-table construction with
  consistency/PRI/frequency cut-offs, and Quine–McCluskey minimisation producing
  conservative, parsimonious, and intermediate solutions — as ordinary,
  unit-tested Python functions.
- The gradient-boosting stage enforces a leakage-safe protocol (per-repetition TPE
  tuning on the training fold only, metrics averaged over five fixed-seed 80/20
  hold-outs) so that reported RMSE/R² are honest out-of-sample numbers.

## Zero-install browser version

`mixtriad_studio.html` runs the Stage-1 regression and the complete Stage-3 fsQCA
workflow in your browser — no Python, no installation, no network access (safe for
confidential data). Use it directly at
<https://yanjinlyu.github.io/mixtriad/mixtriad_studio.html>
(the analysis still runs entirely in your own browser; nothing is uploaded), or
download the file and double-click it. Its fsQCA engine is a
line-for-line port of the package engine, differential-tested against it; the
Stage-2 screen is simplified, so use the Python package for the analysis of record.
Full documentation, including an API reference and troubleshooting, is in
`MixTriad_USER_MANUAL.md`.

## Install

```bash
pip install -e .            # core (numpy, pandas, scikit-learn, statsmodels, matplotlib, pyyaml, tabulate)
pip install -e ".[all]"     # + xgboost, optuna, shap (recommended)
```

Python ≥ 3.10. The CI matrix covers Python 3.10 through 3.13 on Ubuntu 24.04. Without the optional extras the pipeline transparently falls back to
scikit-learn's `HistGradientBoostingRegressor` with random search.

## Quick start (CLI)

```bash
python examples/make_dataset.py                  # ships a 388-row synthetic corpus
mixtriad run examples/misinfo_config.yaml        # full three-stage pipeline
```

Artefacts appear in `examples/demo_out/`: tidy CSV tables for every stage,
`fig_importance.png`, `fig_model_comparison.png`, `fig_configurations_outcome.png`,
`fig_configurations_negated.png`, and a consolidated `report.md`.

## Quick start (API)

```python
import pandas as pd
from mixtriad import Pipeline, FsqcaSpec, Schema

df = pd.read_csv("examples/misinfo_videos_synthetic.csv")
schema = Schema(
    outcome="engagement",
    antecedents=["creator_reach", "creator_activity", "audience_youthfulness",
                 "topic_category", "video_duration", "headline_length",
                 "hashtag_count", "emotional_intensity", "visual_realism",
                 "av_coherence", "account_topic_focus"],
    controls=["publication_age"],
    log_transform=["creator_reach", "creator_activity"],
    categorical=["topic_category"],
)
spec = FsqcaSpec(directional={"creator_reach": 1, "account_topic_focus": 1,
                              "emotional_intensity": 1})
p = Pipeline(df, schema, outdir="out").run_all(spec, n_trials=50)

p.reg["ols"]                          # stage 1: tidy OLS table (+ negbin, VIF)
p.boost.metrics                       # stage 2: model-comparison panel
p.boost.retained                      # antecedents above the elbow cut-off
p.qca["outcome"]["solutions"]["intermediate"].to_frame()   # stage 3 recipes
```

Each stage is also importable on its own:

```python
from mixtriad import fsqca
m = fsqca.direct_calibrate(x, full_non=10, crossover=50, full_mem=200)
tt = fsqca.build_truth_table(memberships, outcome, consistency_cutoff=0.8)
sols = fsqca.minimize(tt, memberships, outcome, directional={"A": 1})
```

`mixtriad.krippendorff_alpha(codes)` computes inter-coder reliability for
hand-coded ordinal antecedents (items × coders array, NaN = missing).

## Repository layout

```
mixtriad/            package (data, regression, boosting, fsqca, pipeline, cli)
examples/            synthetic dataset generator + YAML config + demo output
tests/               pytest suite (calibration, Quine–McCluskey, end-to-end)
mixtriad_studio.html zero-install browser companion
MixTriad_USER_MANUAL.md   user manual
docs/                architecture figure source
```

## Testing

```bash
python -m pytest tests -q
```

## Citing

If you use MixTriad, please cite the accompanying SoftwareX article and this repository:

> Y. Lyu, MixTriad: A Python toolkit for triangulating regression, gradient-boosting, and fuzzy-set QCA evidence in observational social-media research, version 1.1.2. Repository: https://github.com/YanjinLyu/mixtriad. Historical archive: <https://doi.org/10.5281/zenodo.22029183> (see `CITATION.cff`).

## License

MIT.
