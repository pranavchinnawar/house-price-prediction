# Progress log

## Step 1: Project setup (done)
- Virtual environment `.venv` created and active.
- Libraries installed: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, streamlit 1.69.0, and others.

## Step 2: Dataset (done)
- `data/raw/train.csv`: 1,460 rows, 81 columns. Target: `SalePrice`.
- `data_description.txt` copied to `data/raw/` for reference.

## Step 3: EDA (done)
- No duplicate rows or duplicate `Id` values.
- Missing values are stored as text: `NA` and `None`, not empty cells. Pandas hides this by default, so we load with `keep_default_na=False` and handle each column on purpose.
- `NA` means "none" in: PoolQC, Alley, Fence, FireplaceQu, MiscFeature, and the garage and basement groups.
- `NA` means "unknown" in: MasVnrType (8 rows), Electrical, and LotFrontage.
- `SalePrice` is right-skewed: mean $180,921, median $163,000. Consider a log transform in Step 4.
- Strongest correlations with price: OverallQual (0.79), GrLivArea (0.71), GarageCars (0.64).
- Outliers: GrLivArea > 4000 includes two `Partial` sales of new homes (rows 523 and 1298) with low prices. Plan: remove them from the training data only, after the train/test split.
- Location: median price ranges from $88,000 (MeadowV) to $315,000 (NridgHt).

## Step 4: Preprocessing (done)
- Split first (80/20, `random_state=42`): 1,168 train / 292 test. Cleaning rules were learned from training data only, to avoid leakage.
- Removed rows 523 and 1298 (GrLivArea over 4,000, Partial new-home sales) from training only. Training set: 1,166 rows.
- Missing values: "NA" became "None" for the basement and garage groups, and "Unknown" for MasVnrType. LotFrontage and MasVnrArea were filled with training medians. Electrical was filled with the training mode.
- Quality columns were ordinal-encoded (None=0, Po=1, Fa=2, TA=3, Gd=4, Ex=5).
- Other text columns were one-hot encoded. Training dropped one baseline column per feature. Test data was aligned to the training columns.
- StandardScaler was fit on training data only.
- Logic lives in `src/preprocessing.py`.

## Step 5: Model building (done)
- 5-fold cross-validation on training data, mean R²: Linear Regression 0.857, Decision Tree 0.703, Random Forest 0.873, Gradient Boosting 0.898.

## Step 6: Evaluation (done)
- Test set, default settings (Train R² / Test R² / MAE / RMSE):
  - Linear Regression: 0.936 / 0.890 / $19,573 / $28,994
  - Decision Tree: 1.000 / 0.775 / $26,409 / $41,510
  - Random Forest: 0.984 / 0.896 / $17,469 / $28,300
  - Gradient Boosting: 0.971 / 0.926 / $15,831 / $23,825
- The Decision Tree's train score of 1.000 is a sign of overfitting.
- A bug in the test encoding was found and fixed during this step (see the notebook). The numbers above are after the fix.

## Step 7: Hyperparameter tuning (done)
- RandomizedSearchCV on Gradient Boosting: 20 candidates, 5-fold CV, scored by R².
- Best parameters: n_estimators=300, max_depth=2, learning_rate=0.1, min_samples_leaf=3, subsample=0.7.
- Best CV R²: 0.912. Final test R²: 0.928.

## Step 8: Saving the model (done)
- `models/house_price_model.joblib` holds the model, scaler, fill statistics, and training column list.
- `models/template_row.csv` is a one-row template the app uses for inputs.

## Step 9: Streamlit app (done)
- `app.py` takes 11 inputs, fills the rest from the template, and runs the same cleaning, encoding, and scaling as training.
- Validation: shows an error when bedrooms and full bathrooms are both 0.
- Shows a disclaimer that predictions are estimates.

## Step 10: Deployment (done)
- Deployed on Streamlit Community Cloud from `main`, file `app.py`.
- Live link: https://house-price-prediction-1st.streamlit.app/

## Testing (done)
- `tests/test_predict.py` has 15 tests covering cleaning, encoding, fill statistics, and predictions from the saved model.
- Run with `python -m pytest tests`. Last run: 15 passed.

## Remaining
- Review the README for changes made in the most recent commits.
- Check the live app once more after the latest commits.