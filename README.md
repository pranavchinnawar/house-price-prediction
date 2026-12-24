# House Price Predictor

A machine learning web app that estimates house sale prices in Ames, Iowa, trained on 2006–2010 sales data.

**Live app:** https://house-price-prediction-1st.streamlit.app/

> These are model estimates based on historical sales. They are not guaranteed market prices.

## What it does

Enter a house's neighborhood, living area, lot size, bedrooms, bathrooms, quality, condition, year built, basement area, and garage capacity. The app returns an estimated sale price.

## Project structure

```
house-price-prediction/
├── app.py                  # Streamlit web app
├── src/preprocessing.py    # cleaning and encoding rules
├── models/                 # saved model and template row
├── notebooks/01_eda.ipynb  # exploratory analysis
├── requirements.txt        # library versions
└── PROGRESS.md             # log of completed steps
```

## Dataset

- **Source:** Kaggle, "House Prices – Advanced Regression Techniques" (Ames Housing data).
- **Size:** 1,460 houses, 81 columns (79 usable features after removing `Id` and the target).
- **Target:** `SalePrice`, the sale price in US dollars.
- **Features:** location (`Neighborhood`), size (`GrLivArea`, `LotArea`, `TotalBsmtSF`), rooms (`BedroomAbvGr`, `FullBath`, `HalfBath`), quality and condition ratings (`OverallQual`, `OverallCond`), age (`YearBuilt`), and garage details.
- **Limitation:** sales happened in 2006–2010 in one city, so the model predicts Ames prices from that period, not current market prices.
## ML workflow

1. **Exploratory analysis.** Checked the data's shape, data types, duplicates, and missing values. Confirmed that `NA` and `None` are text values with specific meanings (no pool, no garage, unknown), not blank cells. Plotted the price distribution, which is right-skewed, and found that living area and quality are the strongest signals. Two large, low-priced sales of unfinished new homes were identified as outliers.
2. **Train/test split.** Split the data 80/20 before any cleaning, with a fixed random seed so results are repeatable. The test set is held back until the final evaluation.
3. **Cleaning, using training data only.** Removed the two outliers from the training set only. Missing numeric values were filled with training medians, unknown categories were labeled `Unknown`, and the redundant `GarageYrBlt` column was dropped.
4. **Encoding.** Ordered quality ratings (`Po` to `Ex`) were mapped to numbers 1–5, with `None` as 0. Unordered text columns were one-hot encoded, dropping one baseline category per column in training. Test data was aligned to the training columns.
5. **Scaling.** Features were standardized with a scaler fitted on the training data.
6. **Model comparison.** Four regressors were compared using 5-fold cross-validation on the training data. Mean R²: Linear Regression 0.857, Decision Tree 0.703, Random Forest 0.873, Gradient Boosting 0.898.
7. **Tuning.** Gradient Boosting was tuned with `RandomizedSearchCV` (20 candidates, 5-fold). Best parameters: `learning_rate=0.1`, `n_estimators=300`, `max_depth=2`, `subsample=0.7`, `min_samples_leaf=3`. Best cross-validation R²: 0.912.
8. **Final evaluation.** The tuned model scored R² = 0.928 on the held-back test set.
9. **Saving.** The model, scaler, fill values, and column list are saved together in `models/house_price_model.joblib`, so the app applies the same steps as training.

**A lesson from the project:** an encoding bug made the test features all zeros for categorical columns, and the test score dropped to 0.829. Comparing the features directly with the training features found the bug. After fixing it, the test score returned to 0.928.
## Model results

All models were trained on the same cleaned training data and scored on the same held-back test set (292 houses). Errors are in US dollars.

| Model | Train R² | Test R² | MAE | MSE | RMSE |
|---|---|---|---|---|---|
| Linear Regression | 0.936 | 0.890 | $19,573 | 840,626,891 | $28,994 |
| Decision Tree | 1.000 | 0.775 | $26,409 | 1,723,095,760 | $41,510 |
| Random Forest | 0.984 | 0.896 | $17,469 | 800,867,280 | $28,300 |
| Gradient Boosting (default settings) | 0.971 | 0.926 | $15,831 | 567,651,177 | $23,825 |
| **Gradient Boosting (tuned, final model)** | – | **0.928** | – | – | – |

**How to read these:**
- **R²** is the share of price variation the model explains. 1.0 is perfect, and 0 means no better than guessing the average.
- **MAE** is the average size of an error, in dollars. A MAE of $15,831 means a typical prediction is about $16,000 off.
- **RMSE** is similar to MAE but penalizes large misses more. It is in dollars, so it's easy to compare with MAE.
- **MSE** is RMSE squared, so it's in squared dollars and hard to interpret directly. It appears here for completeness.

**Overfitting check:** the Decision Tree reached a train R² of 1.000 but only 0.775 on the test set, so it memorized the training data. Gradient Boosting had the smallest gap between training and test scores (0.971 vs 0.926), which is why it was chosen for tuning.

The final tuned model's test R² is 0.928, a small improvement over the default settings. Its MAE and RMSE were not recorded during tuning.
## Screenshots

**Price distribution:** most sales fall between $100,000 and $200,000, with a long tail of expensive houses.

![Distribution of sale prices](assets/screenshots/saleprice_distribution.png)

**Living area vs. price:** price rises with living area, and the spread grows for larger houses. The two low-priced sales above 4,000 sq ft were removed from training.

![Living area vs. sale price](assets/screenshots/living_area_vs_price.png)

**The app:** the input form.

![House Price Estimator form](assets/screenshots/app_home.png)

**The app:** an estimate result.

![Estimate result](assets/screenshots/app_prediction.png)
## Run locally

You need Python 3.11 or newer. These commands work in PowerShell on Windows.

```powershell
git clone https://github.com/pranavchinnawar/house-price-prediction.git
cd house-price-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the address Streamlit prints (usually http://localhost:8501).

The app doesn't need the Kaggle data, because it uses the saved model and `models/template_row.csv`. To rerun the notebook, download `train.csv` from the Kaggle competition and place it in `data/raw/`.