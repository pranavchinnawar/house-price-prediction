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
## TODO: Model results
## TODO: Screenshots
## TODO: Run locally