
import streamlit as st
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import base64
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)
st.markdown("""
<style>

/* Make the Streamlit header scroll normally */
header[data-testid="stHeader"] {
    position: relative !important;
    background: transparent !important;
}

/* Remove fixed positioning from the toolbar */
[data-testid="stToolbar"] {
    position: relative !important;
}

/* Allow the main page to scroll */
.stApp {
    overflow-y: auto;
}

/* Remove unnecessary top spacing */
.block-container {
    padding-top: 1rem;
}

</style>
""", unsafe_allow_html=True)
# Load background image
image_path = Path("images/background.jpg")

with open(image_path, "rb") as image_file:
    encoded_image = base64.b64encode(
        image_file.read()
    ).decode()

# Apply background image
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(
                rgba(0, 0, 0, 0.65),
                rgba(0, 0, 0, 0.65)
            ),
            url("data:image/jpeg;base64,{encoded_image}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    </style>
    """,
    unsafe_allow_html=True
)

# Heading
st.title("🚗 Car Price Prediction System")
st.write("Machine Learning Based Used Car Price Estimator")

# Load dataset
@st.cache_resource
def train_model():
    df = pd.read_csv("cardekho_data.csv")

    features = [
        "Year", "Kms_Driven", "Fuel_Type",
        "Transmission", "Owner"
    ]

    X = df[features]
    y = df["Selling_Price"]

    numeric_features = ["Year", "Kms_Driven", "Owner"]
    categorical_features = ["Fuel_Type", "Transmission"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X, y)

    return model

model = train_model()

# User input
st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input(
        "Manufacturing Year",
        min_value=1990,
        max_value=2026,
        value=2018
    )

    kms = st.number_input(
        "Kilometres Driven",
        min_value=0,
        value=30000
    )

    fuel = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "CNG"]
    )

with col2:
    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"]
    )

    owner = st.selectbox(
        "Previous Owners",
        [0, 1, 2, 3, 4]
    )

# Prediction
if st.button("Predict Car Price"):

    input_data = pd.DataFrame([{
        "Year": year,
        "Kms_Driven": kms,
        "Fuel_Type": fuel,
        "Transmission": transmission,
        "Owner": owner
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated Selling Price: ₹ {prediction:.2f} lakh"
    )

st.caption("Developed using Python, Pandas and Machine Learning")
