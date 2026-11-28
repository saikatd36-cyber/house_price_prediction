# 🏠 House Price Predictor

An end-to-end machine learning project that predicts house prices using scikit-learn.
It compares several regression models, picks the best one with cross-validation,
saves it, and serves predictions through a CLI and a Streamlit web app.

## Features
- Data loading from **California Housing**, **synthetic data** (offline), or **your own CSV**
- Preprocessing pipeline (missing-value imputation + scaling)
- Model comparison: Linear Regression, Ridge, Random Forest, Gradient Boosting (5-fold CV)
- Evaluation with MAE, RMSE and R²
- Plots: actual vs predicted, permutation feature importance
- CLI predictions and an interactive **Streamlit** app
- Unit tests with `pytest`

## Project structure
```
house-price-predictor/
├── app.py               # Streamlit web app
├── src/
│   ├── data.py          # data loading / synthetic generator
│   ├── train.py         # model comparison, training, saving
│   └── predict.py       # CLI + reusable predict function
├── tests/test_pipeline.py
├── models/              # saved model + metadata (generated)
├── reports/             # plots (generated)
├── data/                # put your own CSVs here
└── requirements.txt
```

## Quick start
```bash
git clone https://github.com/<your-username>/house-price-predictor.git
cd house-price-predictor
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # train on California Housing
streamlit run app.py                 # launch the web app
```

### Other ways to train
```bash
python -m src.train --data synthetic                          # no internet needed
python -m src.train --data data/houses.csv --target SalePrice # your own dataset
```
Your CSV only needs a numeric target column; all other numeric columns are used as features.

### Predict from the command line
```bash
python -m src.predict --input '{"area_sqft": 2200, "bedrooms": 3, "bathrooms": 2}'
```
Missing features default to the dataset median.

### Run tests
```bash
pytest
```

## Results
Run training to see your own numbers. Example on the synthetic dataset:

| Metric | Value |
|--------|-------|
| R²     | ~0.97 |
| MAE    | ~18.5k |

(On California Housing, Gradient Boosting typically wins with R² ≈ 0.80.)
Plots are saved to `reports/`.

## Ideas to extend
- Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV`
- Categorical features (one-hot encoding) such as neighborhood
- Try XGBoost / LightGBM
- Deploy the app on Streamlit Community Cloud or Hugging Face Spaces

## License
MIT
