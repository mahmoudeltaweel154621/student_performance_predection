import streamlit as st
import pandas as pd

@st.cache_data
def load_data(file):
    """Loads CSV or Excel file into a pandas DataFrame."""
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file, sep=None, engine='python')
        elif file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file)
        else:
            return None, "Unsupported file format."
        return df, None
    except Exception as e:
        return None, str(e)
        
def get_data_summary(df):
    """Returns basic summary of the DataFrame."""
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'dtypes': df.dtypes.astype(str).to_dict()
    }
    return summary


st.set_page_config(page_title="Upload Data", page_icon="📂", layout="wide")

st.title("📂 Upload Dataset")

uploaded_file = st.file_uploader("Upload your student performance dataset (CSV or Excel)", type=['csv', 'xls', 'xlsx'])

if uploaded_file is not None:
    with st.spinner('Loading data...'):
        df, error = load_data(uploaded_file)
        
    if error:
        st.error(f"Error loading file: {error}")
    else:
        st.session_state['df'] = df
        # Reset downstream variables
        st.session_state['df_preprocessed'] = None
        st.session_state['model'] = None
        st.success("Data loaded successfully!")

if st.session_state.get('df') is not None:
    df = st.session_state['df']
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    
    st.subheader("Dataset Summary")
    col1, col2, col3 = st.columns(3)
    
    summary = get_data_summary(df)
    
    with col1:
        st.metric("Total Rows", summary['shape'][0])
    with col2:
        st.metric("Total Columns", summary['shape'][1])
    with col3:
        st.metric("Missing Values", sum(summary['missing_values'].values()))
        
    st.markdown("#### Column Details")
    col_details = pd.DataFrame({
        'Type': pd.Series(summary['dtypes']),
        'Missing Values': pd.Series(summary['missing_values'])
    })
    st.dataframe(col_details)
