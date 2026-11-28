"""Make a prediction from the command line.

Example:
    python -m src.predict --input '{"area_sqft": 2000, "bedrooms": 3}'
    python -m src.predict            # uses median values of every feature
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def load_model():
    path = MODEL_DIR / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("No trained model found. Run `python -m src.train` first.")
    return joblib.load(path), json.loads((MODEL_DIR / "metadata.json").read_text())


def predict_price(features: dict) -> float:
    model, meta = load_model()
    row = {f: features.get(f, meta["ranges"][f]["median"]) for f in meta["features"]}
    return float(model.predict(pd.DataFrame([row]))[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="{}", help="JSON of feature values")
    args = ap.parse_args()
    print(f"Predicted price: {predict_price(json.loads(args.input)):,.2f}")
