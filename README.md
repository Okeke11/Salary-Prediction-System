# Salary Prediction System 💰

## LIVE @ [Salary Prediction System 1](https://salary-prediction-system1.streamlit.app/)

## Overview
This project is a Machine Learning pipeline built with Python and `scikit-learn` that predicts an employee's expected salary based on their demographic and professional background. It uses a **Random Forest Regressor** trained on a real-world dataset to provide highly accurate compensation estimates.

A **Streamlit web app** is included so users can interact with the model through a simple browser-based interface instead of running scripts manually.

## Features
- **Advanced Preprocessing:** Automatically handles categorical variables (One-Hot Encoding for Job Titles/Gender) and ordinal variables (Education Level hierarchy).
- **Robust Evaluation:** Implements **3-Fold Cross-Validation** to ensure the model's accuracy is reliable and not the result of a lucky data split.
- **Error Analysis:** Calculates Mean Absolute Error (MAE) and Standard Deviation to provide realistic confidence intervals for salary predictions.
- **Interactive Frontend:** A Streamlit-based UI that lets users input their details (age, gender, education, job title, experience) and instantly view a predicted salary.

## Tech Stack
- **Language:** Python 3.x
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `streamlit`
- **Algorithm:** Random Forest Regressor
- **Frontend:** Streamlit

## Dataset
The model is trained on `Salary Data.csv`, containing records with the following features:
- Age
- Gender
- Education Level (Bachelor's, Master's, PhD)
- Job Title
- Years of Experience

## Model Performance
Based on rigorous 3-Fold Cross-Validation testing:
- **Accuracy (R² Score):** ~87%
- **Average Error (MAE):** ~$11,967
- **Error Deviation:** ±$3,964

## Usage

### 1. Install dependencies
Ensure you have the required libraries installed:
```bash
pip install pandas numpy scikit-learn streamlit
```

### 2. Run the Streamlit app
Launch the interactive web interface with:
```bash
streamlit run app.py
```
This will open the app in your default browser (typically at `http://localhost:8501`), where you can enter employee details and get a real-time salary prediction.

> **Note:** Replace `app.py` with the actual filename of your Streamlit script if it's named differently.
