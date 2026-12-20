import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. LOAD MACHINE LEARNING MODEL
# =====================================================

@st.cache_resource
def load_model():
    model = joblib.load("customer_churn_model.pkl")
    scaler = joblib.load("customer_churn_scaler.pkl")
    features = joblib.load("customer_churn_features.pkl")
    threshold = joblib.load("churn_threshold.pkl")

    return model, scaler, features, threshold


model, scaler, features, threshold = load_model()


# =====================================================
# 3. LOAD CUSTOMER DATASET
# =====================================================

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


@st.cache_data
def load_data():

    df = pd.read_csv(DATA_URL)

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    return df


try:
    df = load_data()
except Exception as error:
    st.error("Unable to load customer analytics data.")
    st.code(str(error))
    st.stop()


# =====================================================
# 4. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
}

[data-testid="stSidebar"] {
    background-color: #101C35;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 32px;
    font-weight: 750;
    color: #14213D;
}

.subtitle {
    color: #718096;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E5EAF2;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.title("📊 ChurnIQ")

    st.caption("CUSTOMER INTELLIGENCE")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Churn Prediction",
            "About Project"
        ]
    )

    st.divider()

    st.caption("AI-powered customer retention")
    st.caption("Model: Logistic Regression")
    st.caption("Threshold: 40%")


# =====================================================
# 6. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Customer Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor customer behaviour, '
        'revenue and churn patterns.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Calculate business metrics

    total_customers = len(df)

    churned_customers = (df["Churn"] == "Yes").sum()

    retained_customers = (df["Churn"] == "No").sum()

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    retention_rate = (
        retained_customers / total_customers
    ) * 100

    monthly_revenue = df["MonthlyCharges"].sum()

    average_tenure = df["tenure"].mean()

    # KPI cards

    st.subheader("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col3.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    col4.metric(
        "Average Tenure",
        f"{average_tenure:.1f} months"
    )

    st.write("")

    col5, col6 = st.columns(2)

    col5.metric(
        "Customers Churned",
        f"{churned_customers:,}"
    )

    col6.metric(
        "Monthly Charges Total",
        f"${monthly_revenue:,.2f}"
    )

    st.divider()

    # =================================================
    # CUSTOMER CHURN DISTRIBUTION
    # =================================================

    st.subheader("Customer Churn Analysis")

    left, right = st.columns(2)

    with left:

        churn_data = df["Churn"].value_counts().reset_index()

        churn_data.columns = ["Customer Status", "Count"]

        fig = px.pie(
            churn_data,
            names="Customer Status",
            values="Count",
            hole=0.55,
            title="Customer Retention vs Churn",
            color="Customer Status",
            color_discrete_map={
                "Yes": "#EF4444",
                "No": "#2563EB"
            }
        )

        fig.update_layout(
            height=380,
            legend_title="Customer Status"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Churn by Contract Type",
            color_discrete_map={
                "Yes": "#EF4444",
                "No": "#2563EB"
            }
        )

        fig.update_layout(height=380)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # =================================================
    # TENURE ANALYSIS
    # =================================================

    st.subheader("Customer Behaviour Analysis")

    left, right = st.columns(2)

    with left:

        tenure_data = (
            df.groupby("Churn")["tenure"]
            .mean()
            .reset_index()
        )

        tenure_data["Churn"] = tenure_data["Churn"].map({
            "No": "Stayed",
            "Yes": "Churned"
        })

        fig = px.bar(
            tenure_data,
            x="Churn",
            y="tenure",
            color="Churn",
            title="Average Customer Tenure",
            labels={
                "tenure": "Average Months",
                "Churn": "Customer Status"
            },
            color_discrete_map={
                "Stayed": "#2563EB",
                "Churned": "#EF4444"
            }
        )

        fig.update_layout(height=380)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.histogram(
            df,
            x="MonthlyCharges",
            color="Churn",
            nbins=30,
            barmode="overlay",
            opacity=0.75,
            title="Monthly Charges Distribution",
            color_discrete_map={
                "Yes": "#EF4444",
                "No": "#2563EB"
            }
        )

        fig.update_layout(height=380)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # =================================================
    # BUSINESS INSIGHTS
    # =================================================

    st.subheader("Business Insights")

    st.info(
        f"{churn_rate:.2f}% of customers in this dataset "
        "have discontinued the service."
    )

    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    highest_contract = contract_churn.index[0]

    st.warning(
        f"{highest_contract} customers have the highest "
        "churn percentage among contract categories."
    )

    st.success(
        "Businesses can investigate customer experience, "
        "service quality and contract flexibility to improve retention."
    )

    st.caption(
        "Analytics are calculated from the IBM Telco sample dataset, "
        "not from live company customer records."
    )


# =====================================================
# 7. CHURN PREDICTION PAGE
# =====================================================

elif page == "Churn Prediction":

    st.markdown(
        '<div class="main-title">Customer Churn Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter customer information '
        'to estimate churn probability.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    with st.form("customer_form"):

        st.subheader("Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen", ["No", "Yes"]
            )

        with c2:
            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

        with c3:
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=72,
                value=12
            )

        st.divider()

        st.subheader("Services")

        c1, c2, c3 = st.columns(3)

        with c1:
            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

        with c2:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

        with c2:
            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

        with c3:
            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()

        st.subheader("Contract and Billing")

        c1, c2 = st.columns(2)

        with c1:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with c2:
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=70.0
            )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

        submitted = st.form_submit_button(
            "Analyze Customer Churn",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        encoded = pd.get_dummies(
            customer,
            drop_first=True,
            dtype=int
        )

        encoded = encoded.reindex(
            columns=features,
            fill_value=0
        )

        scaled = scaler.transform(encoded)

        probability = model.predict_proba(scaled)[0][1]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        if probability >= threshold:

            col2.error("Higher Churn Risk")

            st.warning(
                "This customer is flagged as being at risk. "
                "Consider reviewing their service experience "
                "and offering suitable retention support."
            )

        else:

            col2.success("Lower Churn Risk")

            st.success(
                "This customer is currently classified as lower risk."
            )

        st.progress(float(probability))

        st.caption(
            "This is a model estimate, not a guarantee of future behaviour."
        )


# =====================================================
# 8. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About ChurnIQ</div>',
        unsafe_allow_html=True
    )

    st.write(
        "ChurnIQ is a machine-learning customer intelligence "
        "application designed to estimate customer churn risk."
    )

    st.subheader("Project Objectives")

    st.write("- Understand customer behaviour.")
    st.write("- Predict possible customer churn.")
    st.write("- Analyze customer retention patterns.")
    st.write("- Help businesses plan retention activities.")

    st.subheader("Technology Stack")

    st.write("- Python")
    st.write("- Pandas")
    st.write("- Scikit-learn")
    st.write("- Plotly")
    st.write("- Streamlit")

    st.subheader("Model Information")

    st.write("Algorithm: Logistic Regression")
    st.write("Dataset: IBM Telco Customer Churn")
    st.write("Training records: 7,043")
    st.write("Test accuracy: Approximately 80.70%")
    st.write("Prediction threshold: 40%")

    st.info(
        "This is an educational prototype. Validate predictions "
        "on representative business data before using them "
        "for real customer decisions."
    )


# =====================================================
# 9. FOOTER
# =====================================================

st.divider()

st.caption(
    "ChurnIQ | AI-Powered Customer Intelligence Platform"
)