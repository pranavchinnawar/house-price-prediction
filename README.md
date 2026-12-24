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

## TODO: Dataset

- **Source:** Kaggle, "House Prices – Advanced Regression Techniques" (Ames Housing data).
- **Size:** 1,460 houses, 81 columns (79 usable features after removing `Id` and the target).
- **Target:** `SalePrice`, the sale price in US dollars.
- **Features:** location (`Neighborhood`), size (`GrLivArea`, `LotArea`, `TotalBsmtSF`), rooms (`BedroomAbvGr`, `FullBath`, `HalfBath`), quality and condition ratings (`OverallQual`, `OverallCond`), age (`YearBuilt`), and garage details.
- **Limitation:** sales happened in 2006–2010 in one city, so the model predicts Ames prices from that period, not current market prices.
## TODO: ML workflow
## TODO: Model results
## TODO: Screenshots
## TODO: Run locally