import math
from datetime import datetime
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =========================
# App configuration
# =========================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "Telco_Customer_Churn_Dataset  (3).csv"

PAGE_STYLES = """
<style>
body {
    background-color: #0e1117;
    color: #e9ecef;
}
section.main .block-container {
    padding: 1rem 2rem 2rem 2rem;
    max-width: 1600px;
}
.stButton>button {
    background-color: #6c63ff;
    color: white;
    border: none;
}
.stButton>button:hover {
    background-color: #5a54d1;
}
.css-1offfwp.e1fqkh3o3 {
    background-color: #111827;
}
div.stDownloadButton>button {
    background-color: #22c55e;
    color: #0f172a;
    font-weight: 600;
}
</style>
"""
st.markdown(PAGE_STYLES, unsafe_allow_html=True)

st.title("📊 Customer Churn Prediction Dashboard")
st.write(
    "Use the sidebar to enter customer details, then generate a churn risk score with a Random Forest model powered by Telco customer data."
)

# =========================
# Data loading and preprocessing
# =========================

@st.cache_data(show_spinner=False)
def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0)
    df = df.drop(columns=['customerID'])
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df

@st.cache_data(show_spinner=False)
def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    for col in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        df[col] = df[col].map(binary_map)
    df['gender'] = df['gender'].map(binary_map)
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)

    categorical = [
        'MultipleLines',
        'InternetService',
        'OnlineSecurity',
        'OnlineBackup',
        'DeviceProtection',
        'TechSupport',
        'StreamingTV',
        'StreamingMovies',
        'Contract',
        'PaymentMethod',
    ]
    df = pd.get_dummies(df, columns=categorical, drop_first=True)
    return df

@st.cache_resource(show_spinner=False)
def train_model(df: pd.DataFrame):
    data = prepare_features(df)
    X = data.drop(columns=['Churn'])
    y = data['Churn']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=350,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1,
        max_depth=12,
        min_samples_leaf=4,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy, X.columns.tolist()

@st.cache_data(show_spinner=False)
def create_input_row(values: dict) -> pd.DataFrame:
    df = pd.DataFrame([values])
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0)
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(int)

    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
    for col in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        df[col] = df[col].map(binary_map)
    df['gender'] = df['gender'].map(binary_map)

    categorical = [
        'MultipleLines',
        'InternetService',
        'OnlineSecurity',
        'OnlineBackup',
        'DeviceProtection',
        'TechSupport',
        'StreamingTV',
        'StreamingMovies',
        'Contract',
        'PaymentMethod',
    ]
    df = pd.get_dummies(df, columns=categorical, drop_first=True)
    return df

@st.cache_data(show_spinner=False)
def align_input(input_df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_columns]
    return input_df

@st.cache_data(show_spinner=False)
def build_customer_profile(df: pd.DataFrame) -> dict:
    return {
        'churn_rate': df['Churn'].mean(),
        'average_tenure': df['tenure'].mean(),
        'high_value_customers': (df['MonthlyCharges'] > 80).mean(),
    }

# =========================
# Load dataset and train model
# =========================

df = load_dataset(DATA_PATH)
if df.empty:
    st.error(
        'Could not load dataset. Ensure "Telco_Customer_Churn_Dataset  (3).csv" is located next to app.py.'
    )
    st.stop()

model, model_accuracy, model_columns = train_model(df)
profile = build_customer_profile(df)

# =========================
# Sidebar inputs
# =========================

with st.sidebar:
    st.header("Customer Profile")
    st.markdown("### Predict churn risk using customer journey inputs")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 18)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
    online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
    device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])
    tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
    streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
    streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, max_value=300.0, value=75.0, step=0.5)
    total_charges = st.number_input("Total Charges", min_value=0.0, max_value=20000.0, value=1200.0, step=10.0)
    st.markdown("---")
    st.caption("Built with Streamlit, Scikit-learn, Pandas, Plotly. Model retrains automatically from the dataset.")

customer_input = {
    'gender': gender,
    'SeniorCitizen': senior_citizen,
    'Partner': partner,
    'Dependents': dependents,
    'tenure': tenure,
    'PhoneService': phone_service,
    'MultipleLines': multiple_lines,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'OnlineBackup': online_backup,
    'DeviceProtection': device_protection,
    'TechSupport': tech_support,
    'StreamingTV': streaming_tv,
    'StreamingMovies': streaming_movies,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
}

input_df = create_input_row(customer_input)
input_df = align_input(input_df, model_columns)

# =========================
# Page layout
# =========================

col1, col2 = st.columns([2, 1], gap='large')
with col1:
    st.subheader("Model performance")
    st.markdown(
        "<div style='background:#111827; padding:18px; border-radius:16px;'>"
        f"<h3 style='color:#f8fafc;'>Random Forest accuracy</h3>"
        f"<p style='color:#cbd5e1; font-size:22px; margin:0;'>{model_accuracy * 100:.2f}%</p>"
        f"<p style='color:#94a3b8; margin-top:8px;'>Built from {len(df)} Telco customer records.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    metrics_col1.metric("Churn Rate", f"{profile['churn_rate'] * 100:.1f}%")
    metrics_col2.metric("Avg Tenure", f"{profile['average_tenure']:.1f} months")
    metrics_col3.metric("High-value share", f"{profile['high_value_customers'] * 100:.1f}%")

with col2:
    st.subheader("Customer snapshot")
    st.write(
        "This system analyzes customer service usage, billing, and contract details to estimate churn risk."
    )
    chart = px.histogram(
        df,
        x='tenure',
        color='Churn',
        barmode='overlay',
        nbins=20,
        title='Tenure distribution vs churn',
    )
    chart.update_layout(plot_bgcolor='#0b1120', paper_bgcolor='#0e1117', font_color='#e2e8f0')
    st.plotly_chart(chart, use_container_width=True)

st.markdown("---")

# =========================
# Prediction section
# =========================

prediction_container = st.container()
with prediction_container:
    st.subheader("Predict churn probability")
    st.write("Click the button to generate a personalized churn score and customer risk report.")
    if st.button("Run prediction", key='predict_button'):
        churn_probability = model.predict_proba(input_df)[0][1]
        churn_label = "Churn" if churn_probability >= 0.5 else "Stay"
        risk_level = "High risk" if churn_probability >= 0.75 else "Medium risk" if churn_probability >= 0.45 else "Low risk"
        confidence = churn_probability if churn_label == 'Churn' else 1 - churn_probability
        confidence_text = f"{confidence * 100:.1f}% confidence"

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=churn_probability * 100,
                number={'suffix': "%"},
                delta={'reference': 50, 'increasing': {'color': '#ef4444'}, 'decreasing': {'color': '#22c55e'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#94a3b8'},
                    'bar': {'color': '#f97316'},
                    'bgcolor': '#1e293b',
                    'borderwidth': 1,
                    'bordercolor': '#334155',
                    'steps': [
                        {'range': [0, 45], 'color': '#16a34a'},
                        {'range': [45, 75], 'color': '#eab308'},
                        {'range': [75, 100], 'color': '#dc2626'},
                    ],
                    'threshold': {
                        'line': {'color': 'white', 'width': 4},
                        'thickness': 0.75,
                        'value': 50,
                    },
                },
                title={'text': 'Churn probability', 'font': {'size': 18, 'color': '#f8fafc'}},
                domain={'x': [0, 1], 'y': [0, 1]},
            )
        )
        gauge.update_layout(paper_bgcolor='#0e1117', font_color='#e2e8f0', margin=dict(t=0, b=0, l=0, r=0))

        col_a, col_b = st.columns([2, 1], gap='large')
        with col_a:
            st.plotly_chart(gauge, use_container_width=True, theme=None)
        with col_b:
            st.metric("Prediction", churn_label, "")
            st.metric("Risk Level", risk_level, confidence_text)
            st.markdown(
                f"<div style='background:#111827; padding:18px; border-radius:16px;'>"
                f"<p style='color:#cbd5e1; margin:0;'>Monthly charges:</p>"
                f"<h3 style='color:#f8fafc; margin:4px 0 0 0;'>${monthly_charges:.2f}</h3>"
                f"<p style='color:#cbd5e1; margin:4px 0 0 0;'>Tenure: {tenure} months</p>"
                "</div>",
                unsafe_allow_html=True,
            )

        insights = []
        if churn_probability >= 0.75:
            insights.append("This customer has a very high churn risk. Review retention offers immediately.")
        elif churn_probability >= 0.45:
            insights.append("This customer is at medium risk. Improve value messaging and service reliability.")
        else:
            insights.append("This customer is currently stable. Maintain strong engagement to keep satisfaction high.")

        if contract == "Month-to-month":
            insights.append("Month-to-month contracts are vulnerable to churn. Offer a loyalty discount or annual contract upgrade.")
        if paperless_billing == "Yes":
            insights.append("Paperless billing customers respond well to automated service reminders and digital incentives.")
        if internet_service == "Fiber optic" and churn_probability >= 0.45:
            insights.append("Fiber optic users may churn if service quality or price expectations aren't met.")

        st.markdown("### Customer insights")
        for note in insights:
            st.markdown(f"- {note}")

        report = pd.DataFrame(
            [
                {
                    'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'Gender': gender,
                    'SeniorCitizen': senior_citizen,
                    'Partner': partner,
                    'Dependents': dependents,
                    'Tenure': tenure,
                    'PhoneService': phone_service,
                    'InternetService': internet_service,
                    'Contract': contract,
                    'MonthlyCharges': monthly_charges,
                    'TotalCharges': total_charges,
                    'ChurnProbability': f"{churn_probability:.4f}",
                    'RiskLevel': risk_level,
                    'Prediction': churn_label,
                }
            ]
        )

        csv_buffer = StringIO()
        report.to_csv(csv_buffer, index=False)
        csv_bytes = csv_buffer.getvalue().encode('utf-8')

        st.download_button(
            label='Download prediction report',
            data=csv_bytes,
            file_name='churn_prediction_report.csv',
            mime='text/csv',
        )

# =========================
# Bottom insights and feature importance
# =========================

st.markdown("---")
with st.expander("View model insights and dataset details"):
    st.write(
        "The model uses randomized forest ensemble learning on service, billing, and contract features to identify customers who are likely to churn."
    )
    importances = pd.Series(
        model.feature_importances_, index=model_columns
    ).sort_values(ascending=False).head(10)
    fig = px.bar(
        importances,
        x=importances.values,
        y=importances.index,
        orientation='h',
        labels={'x': 'Importance', 'y': 'Feature'},
        title='Top 10 feature importances',
    )
    fig.update_layout(plot_bgcolor='#0e1117', paper_bgcolor='#0e1117', font_color='#f8fafc')
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        f"**Dataset size:** {len(df):,} records  \
        **Input features:** {len(model_columns):,} columns  "
    )

