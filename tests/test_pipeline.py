import numpy as np

from src.data import TARGET, make_synthetic
from src.train import build_pipeline, get_candidates


def test_synthetic_data_shape_and_target():
    df = make_synthetic(200)
    assert TARGET in df.columns
    assert len(df) == 200
    assert df[TARGET].min() > 0


def test_pipeline_learns_signal():
    df = make_synthetic(800)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    pipe = build_pipeline(get_candidates()["Ridge"], X.columns.tolist()).fit(X, y)
    assert pipe.score(X, y) > 0.8


def test_handles_missing_values():
    df = make_synthetic(300)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X.iloc[0, 0] = np.nan
    pipe = build_pipeline(get_candidates()["Ridge"], X.columns.tolist()).fit(X, y)
    assert np.isfinite(pipe.predict(X)).all()
