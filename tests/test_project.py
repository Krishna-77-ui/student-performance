import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core  # noqa: E402
from config import RAW_FEATURE_NAMES  # noqa: E402


def test_dataset_is_bundled():
    raw = core.load_raw()
    assert raw.shape == (395, 33)


def test_sample_input_has_all_columns():
    assert set(pd.read_csv(ROOT / "sample_input.csv").columns) == set(RAW_FEATURE_NAMES)


def test_g3_is_never_a_feature():
    raw = core.load_raw()
    for use_grades in (True, False):
        X, y = core.make_xy(raw, use_grades)
        assert "G3" not in X.columns
        assert set(y) == {0, 1}
        assert ("G1" in X.columns) == use_grades


def test_bundled_models_predict_sensibly():
    models, meta = core.load_models(log=lambda *_: None)
    s = pd.read_csv(ROOT / "sample_input.csv")
    p = core.predict_pass_proba(models["grades"], s, True)
    assert p[0] > 0.5 > p[1]          # strong student vs weak student
    assert len(core.predict_pass_proba(models["early"], s, False)) == 2


def test_validation_detects_missing_column():
    s = pd.read_csv(ROOT / "sample_input.csv").drop(columns=["Mjob"])
    assert core.validate_input(s, True)
