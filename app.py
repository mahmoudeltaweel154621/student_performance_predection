import streamlit as st
import os

st.set_page_config(
    page_title="SIAS - Student Intelligence Analytics System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS if exists
css_path = os.path.join("assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("🎓 Student Intelligence Analytics System (SIAS)")
st.markdown("""
Welcome to the **Student Intelligence Analytics System (SIAS)**! 

This is a smart ML-powered dashboard that acts as a digital academic advisor brain. It turns raw student data into actionable insights and predictions.

### 🚀 Features:
- 📂 **Upload Data**: Ingest student data (CSV or Excel).
- 📊 **EDA & Visualization**: Discover learning patterns and visually explore data.
- ⚙️ **Preprocessing**: Clean, scale, and encode data for machine learning.
- 🤖 **Model Training**: Train classification, regression, or clustering models to predict outcomes or segment students.
- 📈 **Evaluation**: Evaluate model performance and explain performance drivers.

👈 **Select a page from the sidebar to get started!**
""")

# Initialize session state variables
if 'df' not in st.session_state:
    st.session_state['df'] = None
if 'df_preprocessed' not in st.session_state:
    st.session_state['df_preprocessed'] = None
if 'model' not in st.session_state:
    st.session_state['model'] = None
if 'model_type' not in st.session_state:
    st.session_state['model_type'] = None
if 'X_test' not in st.session_state:
    st.session_state['X_test'] = None
if 'y_test' not in st.session_state:
    st.session_state['y_test'] = None
if 'y_pred' not in st.session_state:
    st.session_state['y_pred'] = None
if 'target_col' not in st.session_state:
    st.session_state['target_col'] = None
if 'features' not in st.session_state:
    st.session_state['features'] = None

# Ensure directories exist
os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)
