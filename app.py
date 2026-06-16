import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

# --- 1. SET UP THE WEB PAGE ---
st.set_page_config(page_title="Salary Predictor", page_icon="💰")
st.title("💰 Machine Learning Salary Predictor")
st.write("Enter the employee details below to predict their expected salary based on real data.")

# --- 2. TRAIN THE MODEL (Runs automatically when app starts) ---
@st.cache_resource # This tells Streamlit to only train the model ONCE, making the app fast!
def load_model():
    df = pd.read_csv('Salary Data.csv').dropna()
    X = df[['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']]
    y = df['Salary']

    preprocessor = ColumnTransformer(
        transformers=[
            ('edu', OrdinalEncoder(categories=[["Bachelor's", "Master's", "PhD"]]), ['Education Level']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['Gender', 'Job Title'])
        ], remainder='passthrough')

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    pipeline.fit(X, y)
    
    # Get lists for the dropdown menus
    job_titles = sorted(df['Job Title'].unique())
    return pipeline, job_titles

# Load model and lists
model, job_titles_list = load_model()

# --- 3. BUILD THE USER INTERFACE ---
st.header("Employee Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=80, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    education = st.selectbox("Education Level", ["Bachelor's", "Master's", "PhD"])

with col2:
    job_title = st.selectbox("Job Title", job_titles_list)
    experience = st.slider("Years of Experience", 0, 40, 5)

# --- 4. PREDICTION BUTTON ---
if st.button("Predict Salary 🚀"):
    # Put the user inputs into a dataframe
    input_data = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Education Level': education,
        'Job Title': job_title,
        'Years of Experience': experience
    }])
    
    # Ask the model to predict
    prediction = model.predict(input_data)[0]
    
    # Show the result in a nice green box!
    st.success(f"### Expected Salary: ${prediction:,.2f}")