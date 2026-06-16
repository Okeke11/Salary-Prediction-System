import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

df = pd.read_csv('Salary Data.csv').dropna()
X = df[['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']]
y = df['Salary']

edu_order = [["Bachelor's", "Master's", "PhD"]]
preprocessor = ColumnTransformer(
    transformers=[
        ('edu', OrdinalEncoder(categories=edu_order), ['Education Level']),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Gender', 'Job Title'])
    ],
    remainder='passthrough'
)

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

#  3-FOLD CROSS-VALIDATION

print("Running 3-Fold Cross-Validation (This tests the data 3 times)...")

r2_scores = cross_val_score(pipeline, X, y, cv=3, scoring='r2')
mae_scores = -cross_val_score(pipeline, X, y, cv=3, scoring='neg_mean_absolute_error')

print("\n--- Cross-Validation Results ---")
print(f"Accuracy across the 3 tests: {r2_scores}")
print(f"Final Average Accuracy (R²): {np.mean(r2_scores):.2f}")
print(f"Average Inaccuracy (MAE): ${np.mean(mae_scores):,.2f}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

prediction_errors = y_test - y_pred 

print("\n--- Error Deviation ---")
print(f"Standard Deviation of Error: ${np.std(prediction_errors):,.2f}")
print(f"Meaning: If we predict a salary, the true salary is usually within ±${np.std(prediction_errors):,.2f} of our guess.")

def predict_salary(age, gender, education, job_title, experience):
    input_data = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Education Level': education,
        'Job Title': job_title,
        'Years of Experience': experience
    }])
    
    prediction = pipeline.predict(input_data)[0]
    return f"\nExpected Salary for a {education} {job_title}: ${prediction:,.2f}"

print(predict_salary(age=30, gender="Male", education="Bachelor's", job_title="Software Engineer", experience=5))