import joblib
import pandas as pd
import streamlit as st
from src.preprocessing import clean, encode

st.set_page_config(page_title="House Price Estimator", page_icon="🏠", layout="centered")

NEIGHBORHOODS = [
    "NAmes", "BrkSide", "Sawyer", "NridgHt", "NoRidge", "StoneBr", "Timber", "Somerst",
    "Veenker", "Crawfor", "ClearCr", "CollgCr", "Blmngtn", "NWAmes", "Gilbert", "SawyerW",
    "Mitchel", "NPkVill", "SWISU", "Blueste", "Edwards", "OldTown", "BrDale", "IDOTRR", "MeadowV",
]


@st.cache_resource
def load_bundle():
    return joblib.load("models/house_price_model.joblib")


@st.cache_data
def load_template():
    df = pd.read_csv("models/template_row.csv", keep_default_na=False, na_values=[""])
    return df


def predict_price(inputs):
    bundle = load_bundle()
    row = load_template().copy()
    for col, value in inputs.items():
        row[col] = value
    cleaned = clean(row, bundle["stats"])
    encoded = encode(cleaned, columns=bundle["columns"])
    scaled = bundle["scaler"].transform(encoded)
    return float(bundle["model"].predict(scaled)[0])


st.title("🏠 House Price Estimator")
st.caption(
    "Estimates based on 2006–2010 home sales in Ames, Iowa. "
    "These are estimates, not guaranteed market prices."
)

with st.form("house_form"):
    neighborhood = st.selectbox("Neighborhood", sorted(NEIGHBORHOODS))
    col1, col2 = st.columns(2)
    gr_liv_area = col1.number_input("Living area (sq ft)", 300, 6000, 1500, 10)
    lot_area = col2.number_input("Lot area (sq ft)", 1000, 250000, 9000, 100)
    bedrooms = col1.number_input("Bedrooms above ground", 0, 10, 3)
    full_bath = col2.number_input("Full bathrooms", 0, 6, 2)
    half_bath = col1.number_input("Half bathrooms", 0, 4, 0)
    overall_qual = col2.slider("Overall quality (1–10)", 1, 10, 6)
    overall_cond = col1.slider("Overall condition (1–10)", 1, 10, 5)
    year_built = col2.number_input("Year built", 1872, 2010, 1990)
    total_bsmt = col1.number_input("Basement area (sq ft)", 0, 6000, 900, 50)
    garage_cars = col2.number_input("Garage capacity (cars)", 0, 4, 2)
    submitted = st.form_submit_button("Predict price")

if submitted:
    if bedrooms == 0 and full_bath == 0:
        st.error("Enter at least one bedroom or one full bathroom.")
    else:
        inputs = {
            "Neighborhood": neighborhood,
            "GrLivArea": gr_liv_area,
            "LotArea": lot_area,
            "BedroomAbvGr": bedrooms,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "YearBuilt": year_built,
            "TotalBsmtSF": total_bsmt,
            "GarageCars": garage_cars,
        }
        price = predict_price(inputs)
        st.success(f"Estimated sale price: ${price:,.0f}")
        st.info(
            "This is a model estimate based on historical Ames sales. "
            "Actual prices depend on the market, condition, and other factors."
        )