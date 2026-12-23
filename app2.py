
# ============================================================
# TELCO CUSTOMER CHURN PREDICTION WEB APPLICATION
# ============================================================

# 1. IMPORT REQUIRED LIBRARIES

import streamlit as st
import joblib
import pandas as pd
from pathlib import Path


# ============================================================
# 2. CONFIGURE THE STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Telco Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 3. APPLY APPLICATION STYLING
# ============================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #EAF2FF, #F8FAFC);
}

/* Main content area */
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Main title */
h1 {
    color: #102443 !important;
    font-weight: 800 !important;
    letter-spacing: 1px;
}

/* Section headings */
h2, h3 {
    color: #173857 !important;
    font-weight: 700 !important;
}

/* General text */
p, label {
    color: #40566F;
}

/* Input fields */
/* Style dropdown/select boxes */
div[data-baseweb="select"] > div {
    border-radius: 10px;
    border: 1px solid #2563EB;
    background-color: #EAF2FF;
    color: #172554;
}

/* Style text input boxes */
div[data-baseweb="input"] {
    border-radius: 10px;
    background-color: #EAF2FF;
    color: #172554;
}

/* Ensure dropdown text is dark and readable */
div[data-baseweb="select"] span {
    color: #172554 !important;
}

/* Ensure input text is dark and readable */
div[data-baseweb="input"] input {
    color: #172554 !important;
}
/* Number input text and background */
.stNumberInput input {
    background-color: #EAF2FF !important;
    color: #172554 !important;
    border: 1px solid #2563EB !important;
}

/* Number input increment/decrement buttons */
.stNumberInput button {
    background-color: #DBEAFE !important;
    color: #172554 !important;
    border: 1px solid #2563EB !important;
}

/* Predict Customer Churn button */
.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #1D4ED8 !important;
    border-radius: 10px !important;
    font-weight: bold !important;
}

/* Button hover effect */
.stButton > button:hover {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
    border: 1px solid #1E40AF !important;
}


/* Style dropdown options */
ul[role="listbox"] {
    background-color: #F1F5F9;
}

li[role="option"] {
    color: #172554 !important;
}


/* Prediction button */
.stButton > button {
    background: linear-gradient(90deg, #887FBC, #2563EB);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 1.5rem;
    font-weight: 700;
    font-size: 16px;
    width: 100%;
    transition: 0.3s ease;
}

/* Button hover effect */
.stButton > button:hover {
    background: linear-gradient(90deg, #066570, #1746A2);
    color: white;
    border: none;
    transform: translateY(-2px);
}



/* Customer information table */
[data-testid="stDataFrame"] {
    border: 1px solid #D5DFEB;
    border-radius: 12px;
    overflow: hidden;
}

/* Success messages */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Horizontal separators */
hr {
    border-top: 1px solid #D5DFEB;
}

.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #1D4ED8 !important;
    border-radius: 10px !important;
    font-weight: bold !important;
}

.stButton > button:hover {
    background-color: #1E40AF !important;
    color: #FFFFFF !important;
    border: 1px solid #1E3A8A !important;
}
h1 {
background-color: #OB2C4A !
important;
padding: 20px;
border-radius:14px;
text-align:center;
}
</style>
""", unsafe_allow_html=True)




# ============================================================
# 4. APPLICATION TITLE AND INTRODUCTION
# ============================================================

st.markdown(
    '<div '
'style="background: #OB2C4A;'
    'color:white;padding:20px;'
    'border-radius:14px;text-align:c'
'enter;">'
'<h1>Telco Customer Churn '
'Prediction System</h1></div>',
unsafe_allow_html=True)

    
st.write(
    "This application predicts whether a telecommunications "
    "customer is likely to leave the company based on "
    "their demographic profile, services and account information."
)

st.divider()


# ============================================================
# 5. LOAD THE SAVED PREPROCESSOR AND TRAINED MODEL
# ============================================================

# Identify the folder containing this Python application.
APP_FOLDER = Path(__file__).resolve().parent

PREPROCESSOR_PATH = APP_FOLDER / "churn_preprocessor.pkl"
MODEL_PATH = APP_FOLDER / "churn_model.pkl"


@st.cache_resource
def load_prediction_assets():

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(MODEL_PATH)

    return preprocessor, model


try:

    preprocessor, model = load_prediction_assets()

    st.success("Churn prediction model loaded successfully!")

except FileNotFoundError:

    st.error(
        "Model files not found. Please ensure that "
        "churn_preprocessor.pkl and churn_model.pkl "
        "are saved in the same folder as app2.py."
    )

    st.stop()

except Exception as error:

    st.error(f"Error loading prediction files: {error}")

    st.stop()


# ============================================================
# 6. COLLECT CUSTOMER INFORMATION
# ============================================================

# Organise the customer inputs into a form.
# The application processes the inputs when the
# user clicks the prediction button.

with st.form("customer_churn_form"):

    # --------------------------------------------------------
    # 6.1 CUSTOMER PROFILE
    # --------------------------------------------------------

    st.subheader("1. Customer Profile")

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Is the customer a senior citizen?",
            ["No", "Yes"]
        )

    with col2:

        partner = st.selectbox(
            "Does the customer have a partner?",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Does the customer have dependents?",
            ["Yes", "No"]
        )

    st.divider()


    # --------------------------------------------------------
    # 6.2 PHONE AND INTERNET SERVICES
    # --------------------------------------------------------

    st.subheader("2. Phone and Internet Services")

    col1, col2 = st.columns(2)

    with col1:

        phone_service = st.selectbox(
            "Does the customer have phone service?",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Does the customer have multiple phone lines?",
            ["No", "Yes", "No phone service"]
        )

    with col2:

        internet_service = st.selectbox(
            "Internet Service Type",
            ["DSL", "Fiber optic", "No"]
        )

    st.divider()


    # --------------------------------------------------------
    # 6.3 ADDITIONAL INTERNET SERVICES
    # --------------------------------------------------------

    st.subheader("3. Additional Internet Services")

    col1, col2, col3 = st.columns(3)

    with col1:

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    with col2:

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

    with col3:

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()


    # --------------------------------------------------------
    # 6.4 CONTRACT AND PAYMENT INFORMATION
    # --------------------------------------------------------

    st.subheader("4. Contract and Payment Information")

    col1, col2 = st.columns(2)

    with col1:

        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Does the customer use paperless billing?",
            ["Yes", "No"]
        )

    with col2:

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.divider()


    # --------------------------------------------------------
    # 6.5 CUSTOMER ACCOUNT INFORMATION
    # --------------------------------------------------------

    st.subheader("5. Customer Account Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        tenure = st.number_input(
            "Customer Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

    with col2:

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

    with col3:

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            value=840.0,
            step=10.0
        )


    # --------------------------------------------------------
    # 6.6 PREDICTION BUTTON
    # --------------------------------------------------------

    st.divider()

    predict_button = st.form_submit_button(
        "PREDICT CUSTOMER CHURN",
        use_container_width=True
    )


# ============================================================
# 7. PREPARE CUSTOMER INFORMATION
# ============================================================

# Convert senior citizen selection into numerical format.

senior_citizen_value = (
    1 if senior_citizen == "Yes" else 0
)


# Create a DataFrame containing one customer record.
# These are the same 19 features used during model training.

customer_data = pd.DataFrame({

    "gender": [gender],

    "SeniorCitizen": [senior_citizen_value],

    "Partner": [partner],

    "Dependents": [dependents],

    "tenure": [tenure],

    "PhoneService": [phone_service],

    "MultipleLines": [multiple_lines],

    "InternetService": [internet_service],

    "OnlineSecurity": [online_security],

    "OnlineBackup": [online_backup],

    "DeviceProtection": [device_protection],

    "TechSupport": [tech_support],

    "StreamingTV": [streaming_tv],

    "StreamingMovies": [streaming_movies],

    "Contract": [contract],

    "PaperlessBilling": [paperless_billing],

    "PaymentMethod": [payment_method],

    "MonthlyCharges": [monthly_charges],

    "TotalCharges": [total_charges]

})


# ============================================================
# 8. DISPLAY CUSTOMER INFORMATION PREVIEW
# ============================================================

st.subheader("6. Customer Information Preview")

st.write(
    "Review the customer information entered above "
    "before interpreting the prediction."
)

st.dataframe(
    customer_data,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 9. MAKE THE CUSTOMER CHURN PREDICTION
# ============================================================

if predict_button:

    try:

        # Transform the customer information using
        # the preprocessor fitted during model training.

        prepared_customer = preprocessor.transform(
            customer_data
        )


        # Calculate the probability of each prediction class.

        probabilities = model.predict_proba(
            prepared_customer
        )[0]


        # Identify the class corresponding to Churn = Yes.

        model_classes = list(model.classes_)

        if 1 in model_classes:
            churn_class_index = model_classes.index(1)

        elif "Yes" in model_classes:
            churn_class_index = model_classes.index("Yes")

        else:
            raise ValueError(
                "The model does not contain a recognised "
                "Churn = Yes class."
            )


        churn_probability = probabilities[churn_class_index]


        # Apply the selected prediction threshold of 30%.

        threshold = 0.30

        if churn_probability >= threshold:

            prediction = "YES"

        else:

            prediction = "NO"


        # ----------------------------------------------------
        # DISPLAY PREDICTION RESULTS
        # ----------------------------------------------------

        st.divider()

        st.header("7. Customer Churn Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                label="Churn Probability",
                value=f"{churn_probability:.2%}"
            )

        with col2:

            st.metric(
                label="Prediction Threshold",
                value=f"{threshold:.0%}"
            )


        # Display the final prediction prominently.

        if prediction == "YES":

            st.error(
                "PREDICTION: CUSTOMER LIKELY TO CHURN"
            )

            st.warning(
                "The customer has been classified as being "
                "at risk of leaving the telecommunications company."
            )

        else:

            st.success(
                "PREDICTION: CUSTOMER NOT LIKELY TO CHURN"
            )

            st.info(
                "The customer has been classified as "
                "not being at risk of churn under the selected threshold."
            )


        # Display a visual probability indicator.

        st.subheader("Churn Risk Probability")

        st.progress(float(churn_probability))

        if churn_probability >= 0.70:
            st.error("🚨 HIGH RISK OF CUSTOMER CHURN")
            st.warning(
            "Retention Recommendation: Contact this customer immediately, "
            "identify the reasons for potential disengagement, offer personalised "
            "retention incentives, and provide proactive customer support."
        )


    except Exception as error:

        st.error(
            f"An error occurred while generating the prediction: {error}"
        )
