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