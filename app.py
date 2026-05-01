import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt

# --- Load model ---
@st.cache_resource
def load_model():
    with open('churn_model.pkl', 'rb') as f:
        return pickle.load(f)

with open('churn_columns.json') as f:
    cols = json.load(f)
with open('churn_cat_options.json') as f:
    cat_options = json.load(f)
with open('churn_num_stats.json') as f:
    num_stats = json.load(f)

model = load_model()
num_cols = cols['num_cols']
cat_cols = cols['cat_cols']

# --- Page config ---
st.set_page_config(page_title="Customer Churn Predictor", 
                   page_icon="📉", layout="wide")
st.title("📉 Customer Churn Predictor")
st.markdown("Predict whether a telecom customer is likely to churn.")
st.divider()

# --- Tabs ---
tab1, tab2 = st.tabs(["🔮 Predict Single Customer", "📊 Model Insights"])

# ---- TAB 1: Single Prediction ----
with tab1:
    st.subheader("Enter Customer Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Account Info**")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        Contract = st.selectbox("Contract Type", cat_options['Contract'])
        PaymentMethod = st.selectbox("Payment Method", cat_options['PaymentMethod'])
        PaperlessBilling = st.selectbox("Paperless Billing", cat_options['PaperlessBilling'])

    with col2:
        st.markdown("**Charges**")
        MonthlyCharges = st.number_input("Monthly Charges ($)", 
                                          min_value=18.0, max_value=120.0, value=65.0)
        TotalCharges = st.number_input("Total Charges ($)", 
                                        min_value=0.0, max_value=9000.0, 
                                        value=float(tenure * MonthlyCharges))
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])

    with col3:
        st.markdown("**Services**")
        InternetService = st.selectbox("Internet Service", cat_options['InternetService'])
        OnlineSecurity = st.selectbox("Online Security", cat_options['OnlineSecurity'])
        TechSupport = st.selectbox("Tech Support", cat_options['TechSupport'])
        MultipleLines = st.selectbox("Multiple Lines", cat_options['MultipleLines'])

    # Hidden fields — fill with defaults
    defaults = {col: cat_options[col][0] for col in cat_cols}
    defaults.update({
        'Contract': Contract,
        'PaymentMethod': PaymentMethod,
        'PaperlessBilling': PaperlessBilling,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'TechSupport': TechSupport,
        'MultipleLines': MultipleLines,
    })

    st.divider()

    if st.button("🔮 Predict Churn Risk", use_container_width=True, type="primary"):
        input_data = {col: num_stats[col]['median'] for col in num_cols}
        input_data.update({
            'SeniorCitizen': SeniorCitizen,
            'tenure': tenure,
            'MonthlyCharges': MonthlyCharges,
            'TotalCharges': TotalCharges,
        })
        input_data.update(defaults)

        input_df = pd.DataFrame([input_data])
        churn_prob = model.predict_proba(input_df)[0][1]
        churn_pred = model.predict(input_df)[0]

        # Result display
        col_r1, col_r2, col_r3 = st.columns(3)

        with col_r1:
            if churn_pred == 1:
                st.error(f"### ⚠️ High Churn Risk")
            else:
                st.success(f"### ✅ Low Churn Risk")

        with col_r2:
            st.metric("Churn Probability", f"{churn_prob*100:.1f}%")

        with col_r3:
            st.metric("Retention Probability", f"{(1-churn_prob)*100:.1f}%")

        # Risk gauge using progress bar
        st.markdown("**Risk Level:**")
        st.progress(float(churn_prob))

        # Business recommendation
        st.subheader("💡 Business Recommendation")
        if churn_prob > 0.7:
            st.error("🚨 **Immediate action required.** Offer a discount or upgrade to a long-term contract.")
        elif churn_prob > 0.4:
            st.warning("⚠️ **Monitor this customer.** Consider a proactive retention call.")
        else:
            st.success("✅ **Low risk.** No immediate action needed.")

        # Key risk factors
        st.subheader("📋 Customer Profile Summary")
        summary = pd.DataFrame({
            'Feature': ['Contract', 'Tenure', 'Monthly Charges', 
                        'Internet Service', 'Online Security', 'Tech Support'],
            'Value': [Contract, f"{tenure} months", f"${MonthlyCharges:.2f}",
                      InternetService, OnlineSecurity, TechSupport]
        })
        st.table(summary)

# ---- TAB 2: Model Insights ----
with tab2:
    st.subheader("Model Performance — Gradient Boosting")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", "79.6%")
    col2.metric("ROC-AUC", "0.839")
    col3.metric("Precision (Churn)", "64.1%")
    col4.metric("Recall (Churn)", "52.9%")

    st.divider()

    st.subheader("Top Churn Drivers")
    features = ['Contract_Month-to-month', 'tenure', 'TotalCharges',
                'MonthlyCharges', 'InternetService_Fiber optic',
                'OnlineSecurity_No', 'TechSupport_No',
                'PaymentMethod_Electronic check']
    importances = [0.39, 0.13, 0.10, 0.08, 0.08, 0.07, 0.04, 0.04]

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ['#1e3a5f' if i == 0 else '#2563eb' if i < 3 else '#93c5fd' 
              for i in range(len(features))]
    bars = ax.barh(features[::-1], importances[::-1], color=colors[::-1])
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importances — Gradient Boosting')
    for bar, val in zip(bars, importances[::-1]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', va='center', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)

    st.divider()
    st.subheader("Key Business Insights from EDA")
    st.markdown("""
    - 📋 **Month-to-month contracts** have **42.7% churn rate** vs only **2.8%** for two-year contracts
    - 🔌 **Fiber optic** customers churn at **41.9%** — likely due to higher monthly charges
    - 💳 **Electronic check** payment method has the highest churn at **45.3%**
    - 🔐 Customers **without Online Security** churn at **41.8%** vs 14.6% with it
    - 📅 **New customers (low tenure)** are at highest risk — churn drops significantly after month 12
    """)