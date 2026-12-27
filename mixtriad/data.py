"""Stage 0: dataset schema, transformations, and coder-reliability utilities."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class Schema:
    """Declares variable roles for the whole pipeline."""
    outcome: str
    antecedents: List[str]
    controls: List[str] = field(default_factory=list)
    dimensions: Dict[str, str] = field(default_factory=dict)   # var -> ecology dimension
    log_transform: List[str] = field(default_factory=list)     # log1p'd before modelling
    categorical: List[str] = field(default_factory=list)

    missing: str = "drop"
    category_sets: Dict[str, List] = field(default_factory=dict)

    def validate(self, df: pd.DataFrame) -> None:
        missing = [c for c in [self.outcome, *self.antecedents, *self.controls]
                   if c not in df.columns]
        if missing:
            raise KeyError(f"columns missing from data: {missing}")


def clean_cases(df: pd.DataFrame, schema: Schema):
    """Use one sample for all stages. Audit counts without exporting case IDs."""
    schema.validate(df)
    if schema.missing not in ("drop", "error"):
        raise ValueError("missing must be drop or error")
    predictors = schema.antecedents + schema.controls
    cols = [schema.outcome, *predictors]
    if not df.columns.is_unique or len(set(cols)) != len(cols):
        raise ValueError("Use distinct column names and non-overlapping variable roles")
    cats = set(schema.categorical)
    if not (cats | set(schema.log_transform)) <= set(predictors) or cats.intersection(schema.log_transform):
        raise ValueError("Categorical and log-transformed predictors must be distinct declared variables")
    if not set(schema.category_sets) <= cats.intersection(schema.antecedents):
        raise ValueError("category_sets requires categorical antecedents")
    out = df.copy()
    masks = {}
    for c in cols:
        v = out[c]
        if c in cats:
            masks[c] = v.isna() | v.astype("string").str.strip().eq("").fillna(True) | v.isin([np.inf, -np.inf])
        else:
            x = pd.to_numeric(v, errors="coerce")
            malformed = x.isna() & v.notna() & v.astype("string").str.strip().ne("")
            if malformed.any():
                raise ValueError(f"{c}: non-numeric input. Declare nominal predictors in categorical.")
            out[c] = x
            masks[c] = ~np.isfinite(x.astype(float))
            if (c == schema.outcome or c in schema.log_transform) and (x[~masks[c]] <= -1).any():
                raise ValueError(f"{c}: log1p requires values above -1")
    bad = pd.DataFrame(masks).any(axis=1)
    audit = dict(policy=schema.missing, input_rows=len(df), excluded_rows=int(bad.sum()),
                 retained_rows=int((~bad).sum()), invalid_by_column={c: int(m.sum()) for c, m in masks.items()},
                 categorical=schema.categorical, category_sets=schema.category_sets)
    if bad.all():
        raise ValueError("No complete cases remain in declared variables")
    if bad.any():
        msg = f"{int(bad.sum())} of {len(df)} rows have missing or non-finite values in declared variables"
        if schema.missing == "error":
            raise ValueError(msg)
        warnings.warn(msg + ". Using complete cases across stages.", UserWarning, stacklevel=2)
    out = out.loc[~bad].copy()
    for name in cats:
        if out[name].nunique() != out[name].astype(str).nunique():
            raise ValueError(f"{name}: ambiguous mixed category labels. Use one consistent label type.")
        if isinstance(out[name].dtype, pd.CategoricalDtype):
            out[name] = out[name].cat.remove_unused_categories()
    for c, levels in schema.category_sets.items():
        if not isinstance(levels, list) or not levels or not set(levels) <= set(out[c].unique()) or out[c].isin(levels).all():
            raise ValueError(f"{c}: specify a nonempty proper subset of observed categories in category_sets")
    return out, audit


def prepare(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Apply declared transformations; returns a modelling copy of the data."""
    out, _ = clean_cases(df, schema)
    for c in schema.log_transform:
        out[f"log_{c}"] = np.log1p(pd.to_numeric(out[c], errors="coerce"))
    return out


def krippendorff_alpha(codes: np.ndarray) -> float:
    """Krippendorff's alpha for interval data.

    `codes` is an (n_items, n_coders) array; NaN marks missing codes.
    """
    codes = np.asarray(codes, dtype=float)
    vals = codes[~np.isnan(codes)]
    # observed disagreement
    Do_num, Do_den = 0.0, 0
    for row in codes:
        r = row[~np.isnan(row)]
        m = len(r)
        if m < 2:
            continue
        diffs = (r[:, None] - r[None, :]) ** 2
        Do_num += diffs.sum() / (m - 1)
        Do_den += m
    Do = Do_num / Do_den if Do_den else 0.0
    De = ((vals[:, None] - vals[None, :]) ** 2).sum() / (len(vals) * (len(vals) - 1))
    return float(1 - Do / De) if De > 0 else 1.0
