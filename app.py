from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "logistic_regression_model.pkl"
DATA_PATH = BASE_DIR / "cleaned_ecommerce_customer_churn_dataset.csv"

RENAME_MAP = {
    "session_duration_avg": "avg_session_duration",
    "average_order_value": "avg_order_value",
    "payment_method_diversity": "num_payment_methods",
    "social_media_engagement_score": "social_engagement_score",
    "customer_service_calls": "support_calls",
    "product_reviews_written": "reviews_written",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)

    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["signup_quarter", "city"])
    df.columns = df.columns.str.lower().str.strip()
    df = df.rename(columns=RENAME_MAP)

    X = df.drop(columns=["churned"])
    y = df["churned"]

    X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train = X_train.copy()

    label_encoders = {}
    for col in ["gender", "country"]:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col])
        label_encoders[col] = le

    scaler = StandardScaler()
    scaler.fit(X_train)

    return model, label_encoders, scaler, list(X.columns)


st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("Customer Churn Prediction")
st.write("Enter the customer details below and click Predict.")

model, label_encoders, scaler, feature_columns = load_artifacts()

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=38, step=1)
        gender = st.selectbox("Gender", list(label_encoders["gender"].classes_))
        country = st.selectbox("Country", list(label_encoders["country"].classes_))
        membership_years = st.number_input("Membership Years", min_value=0.0, max_value=20.0, value=3.0, step=0.1)
        login_frequency = st.number_input("Login Frequency", min_value=0.0, max_value=100.0, value=12.0, step=1.0)
        avg_session_duration = st.number_input("Average Session Duration", min_value=0.0, max_value=120.0, value=27.6, step=0.5)
        pages_per_session = st.number_input("Pages per Session", min_value=0.0, max_value=50.0, value=8.7, step=0.5)
        cart_abandonment_rate = st.number_input("Cart Abandonment Rate (%)", min_value=0.0, max_value=100.0, value=57.1, step=0.5)
        wishlist_items = st.number_input("Wishlist Items", min_value=0, max_value=50, value=4, step=1)
        total_purchases = st.number_input("Total Purchases", min_value=0.0, max_value=200.0, value=13.0, step=1.0)
        avg_order_value = st.number_input("Average Order Value", min_value=0.0, max_value=10000.0, value=123.0, step=1.0)

    with col2:
        days_since_last_purchase = st.number_input("Days Since Last Purchase", min_value=0.0, max_value=365.0, value=30.0, step=1.0)
        discount_usage_rate = st.number_input("Discount Usage Rate (%)", min_value=0.0, max_value=100.0, value=42.0, step=0.5)
        returns_rate = st.number_input("Returns Rate (%)", min_value=0.0, max_value=100.0, value=6.7, step=0.5)
        email_open_rate = st.number_input("Email Open Rate (%)", min_value=0.0, max_value=100.0, value=20.9, step=0.5)
        support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=5, step=1)
        reviews_written = st.number_input("Reviews Written", min_value=0, max_value=50, value=3, step=1)
        social_engagement_score = st.number_input("Social Engagement Score", min_value=0.0, max_value=100.0, value=29.4, step=0.5)
        mobile_app_usage = st.number_input("Mobile App Usage", min_value=0.0, max_value=100.0, value=19.4, step=0.5)
        num_payment_methods = st.number_input("Number of Payment Methods", min_value=1.0, max_value=10.0, value=2.0, step=1.0)
        lifetime_value = st.number_input("Lifetime Value", min_value=0.0, max_value=20000.0, value=1440.0, step=10.0)
        credit_balance = st.number_input("Credit Balance", min_value=0.0, max_value=20000.0, value=1966.0, step=10.0)

    submitted = st.form_submit_button("Predict")

if submitted:
    user_data = {
        "age": float(age),
        "gender": gender,
        "country": country,
        "membership_years": membership_years,
        "login_frequency": login_frequency,
        "avg_session_duration": avg_session_duration,
        "pages_per_session": pages_per_session,
        "cart_abandonment_rate": cart_abandonment_rate,
        "wishlist_items": float(wishlist_items),
        "total_purchases": total_purchases,
        "avg_order_value": avg_order_value,
        "days_since_last_purchase": days_since_last_purchase,
        "discount_usage_rate": discount_usage_rate,
        "returns_rate": returns_rate,
        "email_open_rate": email_open_rate,
        "support_calls": float(support_calls),
        "reviews_written": float(reviews_written),
        "social_engagement_score": social_engagement_score,
        "mobile_app_usage": mobile_app_usage,
        "num_payment_methods": num_payment_methods,
        "lifetime_value": lifetime_value,
        "credit_balance": credit_balance,
    }

    input_df = pd.DataFrame([user_data])[feature_columns]

    for col in ["gender", "country"]:
        input_df[col] = label_encoders[col].transform(input_df[col])

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]                  
                                                               
    #arrayy([0])not churn 
    #array([1]) churn
    churn_prob = model.predict_proba(input_scaled)[0][1]
    #array([[0.30, 0.70]]) propa of churn (1)
    if prediction == 1:
        st.error(f"Prediction: Churn (Probability: {churn_prob:.1%})")
    else:
        st.success(f"Prediction: Not Churn (Churn Probability: {churn_prob:.1%})")
