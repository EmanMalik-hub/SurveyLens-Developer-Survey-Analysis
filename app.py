import os
import streamlit as st
import pandas as pd
import joblib
from scipy.sparse import hstack

# Page title
st.title("SurveyLens: Public Survey & Opinion Data Explorer")

st.write("Explore the Stack Overflow Developer Survey 2026.")

# Dataset Overview
st.header("Dataset Overview")
st.write("Total Rows: 30,903")
st.write("Total Columns: 212")


# Load Dataset
@st.cache_data
def load_data():

    possible_files = [
        "surveyclean_fixed.csv.gz",
        "surveylearn4.csv",
        "surveyclearn4.csv"
    ]

    for file in possible_files:
        if os.path.exists(file):

            if file.endswith(".gz"):
                return pd.read_csv(
                    file,
                    compression="gzip",
                    low_memory=False
                )

            return pd.read_csv(file, low_memory=False)

    raise FileNotFoundError("Dataset file not found in repository.")


df = load_data()


# Explore Survey Data
st.subheader("Explore Survey Data")

countries = sorted(df["Country"].dropna().unique())

selected_countries = st.multiselect(
    "Select Country",
    countries
)

if selected_countries:
    filtered_df = df[
        df["Country"].isin(selected_countries)
    ]
else:
    filtered_df = df.copy()


# Work Setting Filter
st.subheader("Filter by Work Setting")

work_settings = sorted(
    df["WorkSetting"].dropna().unique()
)

selected_work_settings = st.multiselect(
    "Select Work Setting",
    work_settings
)

if selected_work_settings:
    filtered_df = filtered_df[
        filtered_df["WorkSetting"].isin(selected_work_settings)
    ]


# Filtered Dataset Preview
st.subheader("Filtered Dataset Preview")

st.dataframe(filtered_df.head(10))


# Country Distribution
st.subheader("Country-wise Developer Distribution")

country_counts = filtered_df["Country"].value_counts()

st.bar_chart(country_counts)


# Load Model and Encoder
@st.cache_resource
def load_model():

    model = joblib.load("survey_model.pkl")
    encoder = joblib.load("survey_encoder.pkl")

    return model, encoder


model, encoder = load_model()


# Employment Prediction
st.subheader("Employment Prediction")

education = st.selectbox(
    "Select Education",
    [x for x in encoder.categories_[0] if pd.notna(x)]
)

age = st.selectbox(
    "Select Age Group",
    [x for x in encoder.categories_[1] if pd.notna(x)]
)

workexp = st.number_input(
    "Enter Work Experience (Years)",
    min_value=0.0,
    max_value=60.0,
    value=12.0
)

work_setting = st.selectbox(
    "Select Work Setting",
    [x for x in encoder.categories_[2] if pd.notna(x)]
)


# Prediction Button
if st.button("Predict Employment"):

    input_categorical = pd.DataFrame({
        "Education": [education],
        "Age": [age],
        "WorkSetting": [work_setting]
    })

    encoded_input = encoder.transform(input_categorical)

    final_input = hstack(
        [encoded_input, [[workexp]]],
        format="csr"
    )

    prediction = model.predict(final_input)

    st.success(f"Predicted Employment Status: {prediction[0]}")

    st.success(
        f"Predicted Employment Status: {prediction[0]}"
    )
