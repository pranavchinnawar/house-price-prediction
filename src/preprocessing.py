import pandas as pd

NONE_COLS = [
    "PoolQC", "Alley", "Fence", "FireplaceQu", "MiscFeature",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
]
QUALITY_COLS = [
    "ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "FireplaceQu",
    "HeatingQC", "KitchenQual", "GarageQual", "GarageCond", "PoolQC",
]
QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}


def fit_stats(X):
    """Learn fill values from the training data only."""
    return {
        "lot_median": pd.to_numeric(X["LotFrontage"], errors="coerce").median(),
        "area_median": pd.to_numeric(X["MasVnrArea"], errors="coerce").median(),
        "elec_mode": X.loc[X["Electrical"] != "NA", "Electrical"].mode()[0],
    }


def clean(df, stats):
    """Apply the cleaning rules. Works on training and test data alike."""
    df = df.copy()
    for col in NONE_COLS:
        df[col] = df[col].replace("NA", "None")
    df["LotFrontage"] = pd.to_numeric(df["LotFrontage"], errors="coerce").fillna(stats["lot_median"])
    df["MasVnrArea"] = pd.to_numeric(df["MasVnrArea"], errors="coerce").fillna(stats["area_median"])
    df["MasVnrType"] = df["MasVnrType"].replace("NA", "Unknown")
    df["Electrical"] = df["Electrical"].replace("NA", stats["elec_mode"])
    for col in QUALITY_COLS:
        df[col] = df[col].map(QUALITY_MAP)
    return df.drop(columns=["Id", "SalePrice", "GarageYrBlt"], errors="ignore")


def encode(df, columns=None):
    """One-hot encode text columns. Training drops one baseline column per feature;
    test data is encoded the same way and then aligned to the training columns."""
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if columns is None:
        return pd.get_dummies(df, columns=text_cols, drop_first=True, dtype=int)
    df = pd.get_dummies(df, columns=text_cols, dtype=int)
    return df.reindex(columns=columns, fill_value=0)