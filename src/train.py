"""Train, compare and save the best house price model.

Usage:
    python -m src.train                          # California Housing
    python -m src.train --data synthetic         # offline demo data
    python -m src.train --data data/my.csv --target SalePrice
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import TARGET, load_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def build_pipeline(model, numeric_cols):
    pre = ColumnTransformer(
        [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("scale", StandardScaler())]), numeric_cols)]
    )
    return Pipeline([("pre", pre), ("model", model)])


def get_candidates():
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="california", help="california | synthetic | path/to.csv")
    p.add_argument("--target", default=TARGET)
    p.add_argument("--test-size", type=float, default=0.2)
    args = p.parse_args()

    df = load_data(args.data).dropna(subset=[args.target])
    X = df.drop(columns=[args.target]).select_dtypes(include=np.number)
    y = df[args.target]
    numeric_cols = X.columns.tolist()
    print(f"Dataset: {len(df)} rows, {len(numeric_cols)} features -> {numeric_cols}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )

    # 1) Compare models with 5-fold cross-validation
    print("\nCross-validated RMSE (lower is better):")
    scores = {}
    for name, model in get_candidates().items():
        pipe = build_pipeline(model, numeric_cols)
        cv = -cross_val_score(pipe, X_train, y_train, cv=5,
                              scoring="neg_root_mean_squared_error")
        scores[name] = float(cv.mean())
        print(f"  {name:<18} {cv.mean():>12,.3f}  (+/- {cv.std():.3f})")

    best_name = min(scores, key=scores.get)
    print(f"\nBest model: {best_name}")

    # 2) Fit best model and evaluate on held-out test set
    best = build_pipeline(get_candidates()[best_name], numeric_cols).fit(X_train, y_train)
    pred = best.predict(X_test)
    metrics = {
        "model": best_name,
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred)),
    }
    print("Test metrics:", json.dumps(metrics, indent=2))

    # 3) Save model + metadata (used by predict.py and the web app)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_DIR / "model.joblib")
    meta = {
        "target": args.target,
        "features": numeric_cols,
        "ranges": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                       "median": float(X[c].median())} for c in numeric_cols},
        "metrics": metrics,
        "cv_rmse": scores,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    # 4) Plots
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.3, s=10)
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    plt.plot(lims, lims, "r--")
    plt.xlabel("Actual"); plt.ylabel("Predicted")
    plt.title(f"{best_name}: Actual vs Predicted (R2={metrics['R2']:.3f})")
    plt.tight_layout(); plt.savefig(REPORT_DIR / "actual_vs_predicted.png", dpi=150); plt.close()

    imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=42)
    order = np.argsort(imp.importances_mean)
    plt.figure(figsize=(7, 4.5))
    plt.barh(np.array(numeric_cols)[order], imp.importances_mean[order])
    plt.title("Permutation feature importance")
    plt.tight_layout(); plt.savefig(REPORT_DIR / "feature_importance.png", dpi=150); plt.close()

    print(f"\nSaved model to {MODEL_DIR}/ and plots to {REPORT_DIR}/")


if __name__ == "__main__":
    main()
