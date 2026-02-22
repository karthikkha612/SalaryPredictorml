import streamlit as st
import pandas as pd
import joblib
import numpy as np


@st.cache_resource
def load_model():
    model, numeric_cols, categorical_cols, numeric_medians = joblib.load("model/best_salary_model_with_types.pkl")
    return model, numeric_cols, categorical_cols, numeric_medians

model, numeric_cols, categorical_cols, numeric_medians = load_model()


locations = ["Bengaluru", "New York", "San Francisco", "Boston", "Mumbai"]
organizations = ["TechCorp", "MarketInc", "DataLabs", "FinTechCo", "HealthPlus"]
roles = ["Software Engineer", "Marketing Analyst", "Data Scientist", "HR Manager", "Sales Executive"]

def preprocess_user_input(input_dict):
    df = pd.DataFrame([input_dict])
  
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = numeric_medians[col]
        df[col] = df[col].fillna(numeric_medians[col])
  
    for col in categorical_cols:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown")
    return df

st.title("HR Salary Predictor")
st.write("Enter candidate information to predict expected salary (CTC)")


user_input = {}
user_input["Preferred_location"] = st.selectbox("Preferred Location", options=locations, index=0)
user_input["Current_CTC"] = st.number_input("Current CTC", value=500000)
user_input["Department"] = st.selectbox("Department", options=["Engineering", "Marketing", "HR", "Sales", "Data Science", "Unknown"])
user_input["Role"] = st.selectbox("Role", options=roles, index=0)
user_input["Organization"] = st.selectbox("Current Organization", options=organizations, index=0)
user_input["Inhand_Offer"] = st.number_input("Inhand Offer (if any)", value=0)
user_input["No_Of_Companies_worked"] = st.number_input("No. of Companies Worked", min_value=0, max_value=30, value=1)


if st.button("Predict Salary"):
    input_df = preprocess_user_input(user_input)
    
   
    predicted_mean = model.predict(input_df)[0]
    
  
    salary_min, salary_max = None, None
    if hasattr(model.named_steps['model'], 'estimators_'):
        X_preprocessed = model.named_steps['preprocessor'].transform(input_df)
        all_tree_preds = np.array([tree.predict(X_preprocessed) for tree in model.named_steps['model'].estimators_])
        salary_min = all_tree_preds.min()
        salary_max = all_tree_preds.max()
    
  
    result_df = input_df.copy()
    result_df["Predicted_Salary"] = f"₹ {predicted_mean:,.2f}"
    if salary_min is not None and salary_max is not None:
        result_df["Salary_Min"] = f"₹ {salary_min:,.2f}"
        result_df["Salary_Max"] = f"₹ {salary_max:,.2f}"
    
    st.subheader("🏷 Predicted Salary")
    st.dataframe(result_df[[
        "Preferred_location", "Current_CTC", "Department", "Role",
        "Organization", "Inhand_Offer", "No_Of_Companies_worked",
        "Predicted_Salary", "Salary_Min", "Salary_Max"
    ]])

st.caption("Demo Salary Prediction App. Powered by Streamlit")
