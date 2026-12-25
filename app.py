
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Diabetes Insight | ML Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0B1422;
    color: #E8EEF5;
}

/* Hide Streamlit branding */
#MainMenu, footer, header {
    visibility: hidden;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #101E30;
    border-right: 1px solid #23364A;
}

section[data-testid="stSidebar"] * {
    color: #DCE7F2;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #142A3D, #123D46);
    border: 1px solid #24515A;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero-label {
    color: #5DE0C0;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: #F4FAFF;
    font-size: 34px;
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #B6C9D8;
    font-size: 15px;
    max-width: 750px;
    line-height: 1.7;
}

/* Metrics */
.metric-card {
    background: #142438;
    border: 1px solid #263D53;
    border-radius: 15px;
    padding: 19px;
    min-height: 105px;
}

.metric-label {
    color: #8FA7BB;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #F2F8FD;
    font-size: 23px;
    font-weight: 800;
    margin-top: 9px;
}

/* Sections */
.section-heading {
    color: #F0F6FC;
    font-size: 19px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 5px;
}

.section-description {
    color: #91A6B9;
    font-size: 13px;
    margin-bottom: 18px;
}

.input-panel {
    background: #122135;
    border: 1px solid #273C52;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
}

/* Input labels */
.stSelectbox label, .stNumberInput label {
    color: #D5E2ED !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

/* Input backgrounds */
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    background-color: #1A2B40 !important;
    color: #F3F7FB !important;
    border-color: #344B62 !important;
    border-radius: 9px !important;
}

/* Buttons */
.stButton button, .stFormSubmitButton button {
    background: linear-gradient(90deg, #0C9F91, #16B8A2);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px 20px;
    min-height: 48px;
    transition: 0.2s ease;
}

.stButton button:hover, .stFormSubmitButton button:hover {
    background: #18C7AD;
    border: none;
    transform: translateY(-2px);
}

/* Result */
.result-positive {
    background: #38232A;
    border: 1px solid #A94F5C;
    border-radius: 16px;
    padding: 25px;
}

.result-negative {
    background: #15362F;
    border: 1px solid #248D70;
    border-radius: 16px;
    padding: 25px;
}

.result-title {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #A9BAC9;
}

.result-value {
    font-size: 30px;
    font-weight: 800;
    margin-top: 12px;
    margin-bottom: 8px;
}

.result-description {
    color: #C2D0DB;
    font-size: 14px;
    line-height: 1.6;
}

.disclaimer {
    background: #19283A;
    border-left: 4px solid #D6A64B;
    padding: 14px 18px;
    border-radius: 7px;
    color: #B9C7D3;
    font-size: 12px;
    line-height: 1.6;
    margin-top: 20px;
}

.footer {
    color: #71869A;
    font-size: 12px;
    text-align: center;
    padding-top: 25px;
    border-top: 1px solid #24364A;
    margin-top: 35px;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .hero h1 {
        font-size: 25px;
    }
    .hero {
        padding: 22px;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("diabetes_prediction_model.joblib")


try:
    model = load_model()
except Exception as e:
    st.error("The trained model could not be loaded.")
    st.code(str(e))
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 Diabetes Insight")
    st.caption("MACHINE LEARNING APPLICATION")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠  Prediction Dashboard")
    st.markdown("📊  Model Information")
    st.markdown("📁  Dataset Overview")

    st.divider()

    st.markdown("### About this project")
    st.write(
        "This application demonstrates how machine "
        "learning can identify patterns in a diabetes "
        "risk classification dataset."
    )

    st.divider()

    st.caption("MODEL")
    st.markdown("**Random Forest Classifier**")

    st.caption("DATASET")
    st.markdown("**UCI Early Stage Diabetes**")

    st.caption("PROJECT TYPE")
    st.markdown("**Educational Demonstration**")


# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-label">INTELLIGENT HEALTH DATA ANALYSIS</div>
    <h1>Early-Stage Diabetes Prediction</h1>
    <p>
        Explore a machine learning classification system
        that analyzes health-related input features and
        predicts a classification based on patterns learned
        from the Early Stage Diabetes Risk Prediction dataset.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL METRICS
# --------------------------------------------------
m1, m2, m3, m4 = st.columns(4)

metrics = [
    ("MODEL TYPE", "Random Forest"),
    ("INPUT FEATURES", "16"),
    ("DATASET RECORDS", "520"),
    ("TRAINING METHOD", "Supervised ML")
]

for col, (label, value) in zip([m1, m2, m3, m4], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


st.write("")


# --------------------------------------------------
# INPUT FORM
# --------------------------------------------------
st.markdown('<div class="section-heading">Patient Information</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-description">'
    'Complete the fields below to generate a model classification.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("prediction_form"):

    # BASIC INFORMATION
    st.markdown("""
    <div class="input-panel">
        <div class="section-heading">01 — Basic Information</div>
        <div class="section-description">
            Enter the basic demographic information.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        age = st.number_input(
            "Age",
            min_value=16,
            max_value=90,
            value=45,
            help="The age range represented in this dataset is approximately 16–90."
        )

    with c2:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

    st.write("")

    # SYMPTOMS
    st.markdown("""
    <div class="input-panel">
        <div class="section-heading">02 — Symptoms and Indicators</div>
        <div class="section-description">
            Select the response that matches each dataset feature.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        polyuria = st.selectbox(
            "Polyuria — Frequent urination",
            ["No", "Yes"]
        )

        polydipsia = st.selectbox(
            "Polydipsia — Excessive thirst",
            ["No", "Yes"]
        )

        sudden_weight_loss = st.selectbox(
            "Sudden weight loss",
            ["No", "Yes"]
        )

        weakness = st.selectbox(
            "Weakness",
            ["No", "Yes"]
        )

        polyphagia = st.selectbox(
            "Polyphagia — Excessive hunger",
            ["No", "Yes"]
        )

        genital_thrush = st.selectbox(
            "Genital thrush",
            ["No", "Yes"]
        )

        visual_blurring = st.selectbox(
            "Visual blurring",
            ["No", "Yes"]
        )

        itching = st.selectbox(
            "Itching",
            ["No", "Yes"]
        )

    with col2:
        irritability = st.selectbox(
            "Irritability",
            ["No", "Yes"]
        )

        delayed_healing = st.selectbox(
            "Delayed healing",
            ["No", "Yes"]
        )

        partial_paresis = st.selectbox(
            "Partial paresis",
            ["No", "Yes"]
        )

        muscle_stiffness = st.selectbox(
            "Muscle stiffness",
            ["No", "Yes"]
        )

        alopecia = st.selectbox(
            "Alopecia — Hair loss",
            ["No", "Yes"]
        )

        obesity = st.selectbox(
            "Obesity",
            ["No", "Yes"]
        )

    st.write("")

    submitted = st.form_submit_button(
        "✦  Generate Prediction",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------
if submitted:

    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Polyuria": polyuria,
        "Polydipsia": polydipsia,
        "sudden weight loss": sudden_weight_loss,
        "weakness": weakness,
        "Polyphagia": polyphagia,
        "Genital thrush": genital_thrush,
        "visual blurring": visual_blurring,
        "Itching": itching,
        "Irritability": irritability,
        "delayed healing": delayed_healing,
        "partial paresis": partial_paresis,
        "muscle stiffness": muscle_stiffness,
        "Alopecia": alopecia,
        "Obesity": obesity
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.divider()

        st.markdown(
            '<div class="section-heading">Prediction Results</div>',
            unsafe_allow_html=True
        )

        if prediction == "Positive":
            st.markdown("""
            <div class="result-positive">
                <div class="result-title">MODEL CLASSIFICATION</div>
                <div class="result-value" style="color:#FF8290;">
                    Positive
                </div>
                <div class="result-description">
                    The Random Forest model classified this
                    input as Positive based on patterns learned
                    from the training dataset.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="result-negative">
                <div class="result-title">MODEL CLASSIFICATION</div>
                <div class="result-value" style="color:#5DE0B0;">
                    Negative
                </div>
                <div class="result-description">
                    The Random Forest model classified this
                    input as Negative based on patterns learned
                    from the training dataset.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("View submitted input data"):
            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "The result represents the model's classification, "
            "not a confirmed health condition."
        )

    except Exception as e:
        st.error("Prediction failed.")
        st.code(str(e))


# --------------------------------------------------
# DISCLAIMER AND FOOTER
# --------------------------------------------------
st.markdown("""
<div class="disclaimer">
    <strong>Educational Use Only:</strong>
    This application is an academic machine learning demonstration.
    It is not a medical diagnostic tool and its predictions must
    not be used to make healthcare decisions.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    DIABETES INSIGHT &nbsp; | &nbsp;
    EARLY STAGE DIABETES RISK PREDICTION
    <br><br>
    Built as an educational Machine Learning Project
</div>
""", unsafe_allow_html=True)
