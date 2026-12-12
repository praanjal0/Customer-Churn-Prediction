import streamlit as st
import pandas as pd
import joblib
# Load Saved Machine Learning Model
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
model_columns = joblib.load("model_columns.pkl")

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Sidebar Navigation

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Churn Analysis", "Prediction"]
)
st.sidebar.success("Customer Churn Prediction System")
st.sidebar.write("Current Page:", page)
st.markdown("""
<style>
    .main {
        background-color: #F5F7FA;
    }

    h1 {
        color: #163A5F;
        font-weight: 700;
    }

    h2, h3 {
        color: #24527A;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)
# Main Heading
st.title("📊 Customer Churn Prediction Dashboard")

st.write(
    "An interactive Machine Learning dashboard "
    "to analyze customer churn."
)

st.success("Dashboard is running successfully!")

st.subheader("About This Project")

st.write("""
This project uses Machine Learning to predict
whether a customer is likely to leave a telecom company.

It uses the Telco Customer Churn dataset and
Logistic Regression algorithm.
""")
# Load Dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

st.subheader("Dataset Overview")

st.write("Total Customers:", df.shape[0])
st.write("Total Columns:", df.shape[1])

st.subheader("Dataset Preview")
st.dataframe(df.head(10))
# Customer Churn Statistics

st.subheader("Customer Churn Statistics")

churn_count = df["Churn"].value_counts()
churn_percentage = (churn_count["Yes"] / len(df)) * 100

st.metric("Customer Churn Rate", f"{churn_percentage:.2f}%")
col1, col2 = st.columns(2)

with col1:
    st.metric("Customers Stayed", churn_count["No"])

with col2:
    st.metric("Customers Churned", churn_count["Yes"])

st.subheader("Churn Distribution")

st.bar_chart(churn_count)
# Churn Percentage Visualization

st.subheader("Customer Churn Percentage")

churn_data = pd.DataFrame({
    "Customer Status": ["Stayed", "Churned"],
    "Percentage": [
        (churn_count["No"] / len(df)) * 100,
        (churn_count["Yes"] / len(df)) * 100
    ]
})

st.bar_chart(
    churn_data.set_index("Customer Status")
)
# Customer Churn Pie Chart

st.subheader("Customer Churn Analysis")

st.write("Customer Retention vs Churn")

st.vega_lite_chart(
    churn_data,
    {
        "mark": {"type": "arc", "innerRadius": 0},
        "encoding": {
            "theta": {"field": "Percentage", "type": "quantitative"},
            "color": {"field": "Customer Status", "type": "nominal"},
            "tooltip": ["Customer Status", "Percentage"]
        }
    }
)
# Monthly Charges Analysis

st.subheader("Monthly Charges Analysis")

churned_customers = df[df["Churn"] == "Yes"]

monthly_charges_data = churned_customers.groupby(
    pd.cut(churned_customers["MonthlyCharges"], bins=5)
).size().reset_index(name="Customers")

monthly_charges_data["MonthlyCharges"] = monthly_charges_data["MonthlyCharges"].astype(str)

st.bar_chart(
    monthly_charges_data.set_index("MonthlyCharges")["Customers"]
)
# Contract-wise Churn Analysis

st.subheader("Contract-wise Churn Analysis")

contract_churn = df.groupby(
    ["Contract", "Churn"]
).size().unstack(fill_value=0)

st.bar_chart(contract_churn)
# Tenure Analysis

st.subheader("Customer Tenure Analysis")

tenure_churn = df.groupby(
    pd.cut(df["tenure"], bins=6)
)["Churn"].value_counts().unstack(fill_value=0)

tenure_churn.index = tenure_churn.index.astype(str)

st.bar_chart(tenure_churn)
# Payment Method Analysis

st.subheader("Payment Method Churn Analysis")

payment_churn = df.groupby(
    ["PaymentMethod", "Churn"]
).size().unstack(fill_value=0)

st.bar_chart(payment_churn)
# Internet Service Analysis

st.subheader("Internet Service Churn Analysis")

internet_churn = df.groupby(
    ["InternetService", "Churn"]
).size().unstack(fill_value=0)

st.bar_chart(internet_churn)
# Senior Citizen Churn Analysis

st.subheader("Senior Citizen Churn Analysis")

senior_churn = df.groupby(
    ["SeniorCitizen", "Churn"]
).size().unstack(fill_value=0)

senior_churn.index = ["Non-Senior Citizens", "Senior Citizens"]

st.bar_chart(senior_churn)
# Key Business Insights

st.subheader("Key Business Insights")

highest_churn_contract = df[df["Churn"] == "Yes"]["Contract"].value_counts().idxmax()

highest_churn_payment = df[df["Churn"] == "Yes"]["PaymentMethod"].value_counts().idxmax()

average_monthly_charges = df[df["Churn"] == "Yes"]["MonthlyCharges"].mean()

st.write("📌 Contract with Highest Churn:", highest_churn_contract)

st.write("📌 Payment Method with Highest Churn:", highest_churn_payment)

st.write("📌 Average Monthly Charges of Churned Customers:",
         round(average_monthly_charges, 2))


# Model Performance

st.subheader("Machine Learning Model Performance")

st.metric(
    label="Model Accuracy",
    value="80.38%"
)

st.info("Algorithm Used: Logistic Regression")
# Customer Churn Prediction

st.header("🔮 Predict Customer Churn")

st.write("Enter customer details to predict whether the customer may leave the company.")

with st.form("prediction_form"):

    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)

    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    online_security = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )

    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, value=70.0
    )

    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=840.0
    )

    submitted = st.form_submit_button("Predict Churn")

if submitted:

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    categorical_columns = [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]

    for col in categorical_columns:
        customer_data[col] = pd.Categorical(
            customer_data[col],
            categories=sorted(df[col].dropna().unique())
        )

    customer_data = pd.get_dummies(
        customer_data,
        drop_first=True
    )

    customer_data = customer_data.reindex(
        columns=model_columns,
        fill_value=0
    )

    customer_scaled = scaler.transform(customer_data)

    prediction = model.predict(customer_scaled)
    probability = model.predict_proba(customer_scaled)[0][1]
    if probability < 0.30:
        risk_level = "Low Risk"
    elif probability < 0.60:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"

    st.subheader("Customer Risk Assessment")
    st.metric("Customer Risk Level", risk_level)

    if prediction[0] == 1:
         st.error("⚠️ This customer is likely to churn.")
    else:
         st.success("✅ This customer is likely to stay.")

    st.metric("Churn Probability", f"{probability * 100:.2f}%")

    report = pd.DataFrame({
        "Prediction": ["Likely to Churn" if prediction[0] == 1 else "Likely to Stay"],
        "Churn Probability": [f"{probability * 100:.2f}%"],
        "Risk Level": [risk_level]
    })

    st.download_button(
        label="📥 Download Prediction Report",
        data=report.to_csv(index=False),
        file_name="customer_churn_report.csv",
        mime="text/csv"
    )