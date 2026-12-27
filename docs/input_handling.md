# Input handling in MixTriad 1.1.2

The Python API and CLI use the same input policy. The browser companion is separate. Set these keys at the top level of the YAML configuration. The Python Schema constructor accepts the same names.

```yaml
missing: drop
categorical: [topic_category]
category_sets: {}
```

## Missing observations

The default complete-case policy checks the outcome, antecedents and controls together. It ignores missing cells in unused columns. Nulls, blank labels and non-finite numbers are invalid. Invalid numeric text raises an error so a missing category declaration cannot silently remove cases. A warning reports the number of rows removed. All stages use the retained sample, including calibration and the negated outcome. Empty samples raise an error. See preprocessing.json for per-column counts and the total excluded. Counts can overlap.

Choose `missing: error` to stop before modelling and resolve incomplete records separately. No automatic imputation is performed. Choose an appropriate strategy for the study's missingness mechanism. Complete-case deletion may change the study population. With pandas CSV defaults, labels like NA may be interpreted as null. For such labels, read the CSV explicitly with the desired null tokens and pass a DataFrame via the API.

## Nominal predictors

Declare all nominal antecedents and controls in categorical, even when stored as integers. Regression omits one reference level in its indicator coding. The predictive models fit dense one-hot encoders separately on every training fold, with columns in first-observed order. Unseen levels in validation or test data give an all-zero block. Each permutation shuffles the original predictor before transformation, preserving valid indicator combinations. Very high cardinality may require substantial memory.

A nominal variable needs a substantive definition before it is eligible for QCA. It stays in regression, prediction and the importance table. Check qca_eligible and report.md. To define membership for categories 1 and 3, use the following setting only if justified by the study.

```yaml
category_sets:
  topic_category: [1, 3]
```

Listed values get membership 1, other observed values get 0. Use strings for text labels. The mapping must be a proper, nonempty subset of observed labels. It specifies one crisp set per variable. Percentile calibration is skipped for this set. Eligibility does not force selection. Explicitly requesting an unmapped category or having no eligible conditions raises an error. Use a fresh output folder after a failed run to avoid mixing old and current files.
