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
house_price_prediction/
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

## Dataset
The default dataset is **California Housing** (20,640 rows, 8 features). Each row is a
neighborhood, and the target is the median house value in units of $100,000.

| Feature | Meaning |
|---------|---------|
| MedInc | Median household income (in $10,000s) |
| HouseAge | Median age of houses in the area (years) |
| AveRooms | Average number of rooms per household |
| AveBedrms | Average number of bedrooms per household |
| Population | Number of people living in the block group |
| AveOccup | Average number of people per household |
| Latitude | North-south location in California |
| Longitude | East-west location in California |

## Quick start
```bash
git clone https://github.com/saikatd36-cyber/house_price_prediction.git
cd house_price_prediction
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                  # train on California Housing
python -m streamlit run app.py       # launch the web app
```

### Other ways to train
```bash
python -m src.train --data synthetic                          # no internet needed
python -m src.train --data data/houses.csv --target SalePrice # your own dataset
```
Your CSV only needs a numeric target column; all other numeric columns are used as features.

### Predict from the command line
```bash
python -m src.predict --input '{"MedInc": 5.0, "HouseAge": 20}'
```
Missing features default to the dataset median.

### Run tests
```bash
pytest
```

## Results
Trained on the California Housing dataset (80/20 train-test split, 5-fold CV for model selection):

| Metric | Value |
|--------|-------|
| Best model | Random Forest |
| R² | 0.806 |
| MAE | 0.327 (≈ $32,700) |
| RMSE | 0.504 |

Plots are saved to `reports/`.

## Ideas to extend
- Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV`
- Categorical features (one-hot encoding) such as neighborhood
- Try XGBoost / LightGBM
- Deploy the app on Streamlit Community Cloud or Hugging Face Spaces

## License
MIT
