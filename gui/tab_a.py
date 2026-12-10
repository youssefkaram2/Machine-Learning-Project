from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODELS = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load_part_a():
    prep = joblib.load(MODELS / "part_a_scaler.joblib")
    options = joblib.load(MODELS / "part_a_options.joblib")
    lin = joblib.load(MODELS / "part_a_linreg.joblib")
    knn = joblib.load(MODELS / "part_a_knn.joblib")
    return prep, options, lin, knn


def show_tab_a():
    prep, options, lin, knn = load_part_a()

    st.subheader("Used car price prediction")
    st.write("Enter the car details and press Predict. The saved models are loaded, not retrained.")

    left, right = st.columns(2)

    with left:
        brand = st.selectbox("Brand", options["brand"])
        fuel_type = st.selectbox("Fuel type", options["fuel_type"],
                                 index=options["fuel_type"].index("Gasoline"))
        transmission_type = st.selectbox("Transmission", options["transmission_type"],
                                         index=options["transmission_type"].index("Automatic"))
        accident = st.selectbox("Accident history", options["accident"],
                                index=options["accident"].index("No"))
        clean_title = st.selectbox("Clean title", options["clean_title"],
                                   index=options["clean_title"].index("Yes"))

    with right:
        year = st.number_input("Model year", min_value=1974, max_value=2025, value=2018, step=1)
        milage = st.number_input("Mileage (miles)", min_value=0, max_value=500000, value=50000, step=1000)
        horsepower = st.number_input("Horsepower", min_value=50, max_value=1100, value=300, step=10)
        engine_liters = st.number_input("Engine size (liters, 0 for electric)", min_value=0.0,
                                        max_value=8.5, value=3.0, step=0.1)
        cylinders = st.number_input("Cylinders (0 for electric)", min_value=0, max_value=16, value=6, step=1)

    if st.button("Predict price", key="predict_a"):

        row = pd.DataFrame([{
            "brand": brand,
            "fuel_type": fuel_type,
            "transmission_type": transmission_type,
            "accident": accident,
            "clean_title": clean_title,
            "milage": milage,
            "car_age": options["ref_year"] - year,
            "horsepower": horsepower,
            "engine_liters": engine_liters,
            "cylinders": cylinders,
        }])


        num = prep["scaler"].transform(row[prep["num_cols"]])
        cat = prep["encoder"].transform(row[prep["cat_cols"]])
        x = np.hstack([num, cat])


        price_lin = max(0, np.expm1(lin.predict(x))[0])
        price_knn = max(0, np.expm1(knn.predict(x))[0])

        col1, col2 = st.columns(2)
        col1.metric("Linear Regression", "$" + format(price_lin, ",.0f"))
        col2.metric("KNN", "$" + format(price_knn, ",.0f"))
        st.caption("The models were trained on cars priced between 2,000 and 500,000 dollars. "
                "Predictions outside this range are not reliable.")