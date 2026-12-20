
import streamlit as st
import pandas as pd
import joblib
import html

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="SalaryIQ | AI Salary Predictor",
    page_icon="💼",
    layout="wide"   
)

# =====================================
# LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_models():
    model = joblib.load("salary_model.pkl")
    preprocessor = joblib.load("salary_preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_models()

# Get categories directly from the trained encoder
encoder = preprocessor.named_transformers_["cat"]

gender_options = list(encoder.categories_[0])
education_options = list(encoder.categories_[1])
job_options = list(encoder.categories_[2])

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #111e32);
    color: #f1f5f9;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #142b42, #164e63);
    padding: 35px;
    border-radius: 22px;
    border: 1px solid #28566b;
    margin-bottom: 35px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin: 0;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.section-title {
    color: #f1f5f9;
    font-size: 24px;
    font-weight: 700;
    margin-bottom: 20px;
}

div[data-testid="stForm"] {
    background: #17263a;
    padding: 25px;
    border: 1px solid #2b4058;
    border-radius: 18px;
}

.stNumberInput label,
.stSelectbox label {
    color: #dbeafe !important;
}

div[data-baseweb="select"] > div {
    background-color: #24364d;
    color: white;
    border-radius: 9px;
}

div[data-testid="stNumberInput"] input {
    background-color: #24364d;
    color: white;
}

.stFormSubmitButton button {
    background: linear-gradient(90deg, #0d9488, #14b8a6);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    width: 100%;
    padding: 12px;
}

.stFormSubmitButton button:hover {
    background: #0f766e;
    color: white;
}

.result-card {
    background: linear-gradient(145deg, #123b49, #164e63);
    border: 1px solid #287d83;
    border-radius: 20px;
    padding: 35px 20px;
    text-align: center;
    margin: 10px 0 25px 0;
}

.result-label {
    color: #a7f3d0;
    font-size: 15px;
    font-weight: 600;
}

.result-value {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin: 18px 0;
}

.result-note {
    color: #cbd5e1;
    font-size: 13px;
}

.info-card {
    background: #17263a;
    border: 1px solid #2b4058;
    border-radius: 15px;
    padding: 18px;
    margin-bottom: 12px;
}

.info-card p {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 7px;
}

.info-card h3 {
    color: #f1f5f9;
    font-size: 17px;
    margin: 0;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 35px 0 10px 0;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# HEADER
# =====================================

st.markdown("""
<div class="hero">
<h1>💼 SalaryIQ</h1>
<p>AI-Powered Annual Salary Prediction Platform</p>
<p>Discover estimated salaries using employee information and Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# =====================================
# MAIN LAYOUT
# =====================================

left, right = st.columns([1.15, 0.85], gap="large")

with left:

    st.markdown(
        '<div class="section-title">👤 Employee Information</div>',
        unsafe_allow_html=True
    )

    with st.form("salary_form"):

        age = st.number_input(
            "Age",
            min_value=18.0,
            max_value=70.0,
            value=30.0,
            step=1.0
        )

        gender = st.selectbox(
            "Gender",
            gender_options
        )

        education = st.selectbox(
            "Education Level",
            education_options
        )

        job = st.selectbox(
            "Job Title",
            job_options
        )

        experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=1.0
        )

        submitted = st.form_submit_button(
            "✨ Predict My Salary",
            use_container_width=True
        )

# =====================================
# PREDICTION
# =====================================

with right:

    st.markdown(
        '<div class="section-title">📊 Prediction Result</div>',
        unsafe_allow_html=True
    )

    if submitted:

        employee = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Education Level": education,
            "Job Title": job,
            "Years of Experience": experience
        }])

        try:
            processed_employee = preprocessor.transform(employee)

            prediction = model.predict(processed_employee)[0]

            # Result card
            result_html = f"""
<div class="result-card">
    <div class="result-label">
        ESTIMATED ANNUAL SALARY (USD)
    </div>
    <div class="result-value">
        ${prediction:,.2f}
    </div>
    <div class="result-note">
        AI-generated annual salary estimation
    </div>
</div>
"""
            st.markdown(result_html, unsafe_allow_html=True)

            st.markdown("**Employee Profile**")

            profile_items = [
                ("JOB TITLE", job),
                ("EDUCATION", education),
                ("EXPERIENCE", f"{experience} Years"),
                ("AGE", f"{age} Years"),
                ("GENDER", gender)
            ]

            for label, value in profile_items:
                safe_value = html.escape(str(value))
                st.markdown(
                    f'<div class="info-card"><p>{label}</p><h3>{safe_value}</h3></div>',
                    unsafe_allow_html=True
                )

            st.info(
                "All salaries are displayed in US Dollars (USD) "
                "per year. This is an AI-generated estimate based "
                "on the training dataset, not a guaranteed actual salary."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    else:

        st.markdown("""
<div class="result-card">
    <div style="font-size:55px;">📈</div>
    <h2 style="color:white;">Ready to Predict?</h2>
    <p style="color:#cbd5e1;">
        Enter employee information and click
        Predict My Salary to see your result.
    </p>
</div>
""", unsafe_allow_html=True)

        st.markdown("""
<div class="info-card">
    <p>POWERED BY</p>
    <h3>Extra Trees Regressor</h3>
</div>
<div class="info-card">
    <p>PLATFORM</p>
    <h3>Python · Scikit-learn · Streamlit</h3>
</div>
<div class="info-card">
    <p>CURRENCY</p>
    <h3>USD - US Dollar</h3>
</div>
""", unsafe_allow_html=True)

# =====================================
# FOOTER
# =====================================

st.markdown("""
<div class="footer">
SalaryIQ | AI & Machine Learning Final Project
</div>
""", unsafe_allow_html=True)
