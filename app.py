import streamlit as st
import pandas as pd

st.title("SurveyLens: Public Survey & Opinion Data Explorer")

st.write("Explore the Stack Overflow Developer Survey 2026.")

st.header("Dataset Overview")

st.write("Total Rows: 30,903")
st.write("Total Columns: 212")
@st.cache_data
def load_data():
    return pd.read_csv("surveyclean_fixed.csv.gz", compression="gzip", low_memory=False)

df = load_data()
st.subheader("Explore Survey Data")

countries = sorted(df["Country"].dropna().unique())

selected_countries = st.multiselect(
    "Select Country",
    countries
)
if selected_countries:
    filtered_df = df[df["Country"].isin(selected_countries)]
else:
    filtered_df = df
    st.subheader("Filter by Work Setting")

work_settings = sorted(df["WorkSetting"].dropna().unique())

selected_work_settings = st.multiselect(
    "Select Work Setting",
    work_settings
)
if selected_work_settings:
    filtered_df = filtered_df[
        filtered_df["WorkSetting"].isin(selected_work_settings)
    ]

st.subheader("Filtered Dataset Preview")
st.dataframe(filtered_df.head())
st.subheader("Country-wise Developer Distribution")

country_counts = filtered_df["Country"].value_counts()

st.bar_chart(country_counts)
import joblib

model = joblib.load("survey_model.pkl")
encoder = joblib.load("survey_encoder.pkl")
st.subheader("Employment Prediction")

education = st.selectbox(
    "Select Education",
    df["Education"].dropna().unique()
)
age = st.number_input(
    "Enter Age",
    min_value=18,
    max_value=100,
    value=25
)
workexp = st.number_input(
    "Enter Work Experience (Years)",
    min_value=0.0,
    max_value=60.0,
    value=12.0
)
work_setting = st.selectbox(
    "Select Work Setting",
    df["WorkSetting"].dropna().unique()
)
if st.button("Predict Employment"):
    input_data = pd.DataFrame({
        "Education": [education],
        "Age": [age],
        "WorkExp": [workexp],
        "WorkSetting": [work_setting]
    })

    encoded_data = encoder.transform(input_data)
    prediction = model.predict(encoded_data)

    st.success(f"Predicted Employment Status: {prediction[0]}")

