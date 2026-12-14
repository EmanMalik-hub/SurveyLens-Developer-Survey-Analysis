import streamlit as st
import pandas as pd

st.title("SurveyLens: Public Survey & Opinion Data Explorer")

st.write("Explore the Stack Overflow Developer Survey 2026.")

st.header("Dataset Overview")

st.write("Total Rows: 30,903")
st.write("Total Columns: 212")
@st.cache_data
def load_data():
    return pd.read_csv("surveylearn4.csv")

df = load_data()
st.subheader("Explore Survey Data")

countries = sorted(df["Country"].dropna().unique())

selected_countries = st.multiselect(
    "Select Country",
    countries
)
st.subheader("Dataset Preview")
st.dataframe(df.head())
