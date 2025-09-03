import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("kc_house_data.csv")


features = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors","grade", "zipcode", "yr_built", "sqft_above", "sqft_basement", "waterfront"]

X = df[features]
y = df["price"]

xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2, random_state=42)

@st.cache_resource
def train_model():
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(xtrain, ytrain)
    return model

model = train_model()


st.title("🏡 House Price Prediction App")
st.write("Enter the details below and click **Predict** to estimate the house price.")
bedrooms = st.slider("Number of bedrooms", 1, 10, 3)
bathrooms = st.slider("Number of bathrooms", 1, 10, 3)
sqft_living = st.slider("Living area (sqft)", 500, 10000, 1000, step=500)
sqft_lot = st.slider("Lot area (sqft)", 1000, 50000, 5000, step=500)
floors = st.slider("Number of floors", 1, 3, 1)
grade = st.slider("House grade (1-13)", 1, 13, 7)
zipcode = st.selectbox("Zipcode", sorted(df["zipcode"].unique()))
yr_built = st.slider("Year built", 1900, 2020, 2000)
sqft_above = st.slider("Living area above ground (sqft)", 500, 10000, 1500, step=100)
sqft_basement = st.slider("Basement area (sqft)", 0, 5000, 0, step=100)
waterfront = st.selectbox("Waterfront view", [0, 1]) 

input_data = pd.DataFrame([[bedrooms, bathrooms, sqft_living, sqft_lot, floors,
                            grade, zipcode, yr_built, sqft_above, sqft_basement, waterfront]],
                          columns=features)

if st.button("Predict"):
    with st.spinner("🔮 Calculating price..."):
        predicted_price = model.predict(input_data)[0]
    st.success(f"💰 Estimated price: **${predicted_price:,.2f}**")

    if predicted_price < 300000:
        st.info("✅ Budget-friendly property. Good for first-time buyers or rental investment.")
    elif predicted_price < 700000:
        st.info("💡 Mid-range property. Balanced option with good features.")
    else:
        st.info("🌟 Premium property. Ideal for families seeking comfort and luxury.")
