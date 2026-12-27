import json
import numpy as np
import pandas as pd
import pytest
from mixtriad import Schema, Pipeline, fsqca
from mixtriad.boosting import _matrix, _Indicators, run_boosting
from mixtriad.regression import _design


@pytest.fixture
def data():
    return pd.DataFrame(
        dict(x=np.arange(40.0), category=["B", "A"] * 20, y=np.arange(40.0) ** 2, unused=np.nan)
    )


def schema(**opts):
    return Schema("y", ["x", "category"], categorical=["category"], **opts)


def test_complete_cases(data, tmp_path):
    data.loc[0, "category"] = None
    data.loc[1, "x"] = np.inf
    data.loc[2, "y"] = np.nan
    data.loc[3, "category"] = " "
    with pytest.warns(UserWarning, match="4 of 40"):
        p = Pipeline(data, schema(), tmp_path)
    X, y = _matrix(p.df, p.schema)
    assert len(X) == len(y) == len(_design(p.df, p.schema)) == 36
    assert json.loads((tmp_path / "preprocessing.json").read_text())["excluded_rows"] == 4
    q = p.stage3_fsqca()
    assert q["conditions"] == ["x"]
    assert q["truth_table"].table.raw_consistency.notna().all()
    assert len(data) == 40


def test_strict(data, tmp_path):
    data.loc[2, "category"] = None
    with pytest.raises(ValueError, match="1 of 40"):
        Pipeline(data, schema(missing="error"), tmp_path)
    data["x"] = np.nan
    with pytest.raises(ValueError, match="No complete"):
        Pipeline(data, schema(), tmp_path)


def test_unmapped_and_explicit(data, tmp_path):
    with pytest.raises(ValueError, match="category_sets"):
        Pipeline(data, schema(), tmp_path).stage3_fsqca(conditions=["category"])
    p = Pipeline(data, schema(category_sets={"category": ["A"]}), tmp_path)
    q = p.stage3_fsqca(conditions=["category"])
    assert q["anchors"]["category"] == {"type": "crisp", "members": ["A"]}
    assert sorted(q["truth_table"].table.n_cases) == [20, 20]
    with pytest.raises(ValueError, match="proper subset"):
        Pipeline(data, schema(category_sets={"category": ["unknown"]}), tmp_path)


def test_unseen_and_label_invariance(data):
    x, _ = _matrix(data, schema())
    enc = _Indicators().fit(x)
    alternative = x.copy()
    alternative["category"] = alternative.category.map({"A": "7", "B": "5"})
    assert np.array_equal(enc.transform(x), _Indicators().fit_transform(alternative))
    x.loc[0, "category"] = "unseen"
    assert not enc.transform(x)[0, 1:].any()


def test_permutation_group(data):
    z = run_boosting(data, schema(), seeds=(42,), n_trials=1, importance_cutoff=-999)
    assert set(z.importance.feature) == {"category", "x"}
    assert z.retained == ["x"]


def test_invalid_membership():
    y = pd.Series([0.0, 1.0])
    m = pd.DataFrame({"x": [np.nan, 0.5]})
    with pytest.raises(ValueError, match="finite"):
        fsqca.build_truth_table(m, y)
    with pytest.raises(ValueError, match="finite"):
        fsqca.necessity_table(m, y)
    with pytest.raises(ValueError, match="finite"):
        fsqca.direct_calibrate(m.x, 0, 1, 2)
