import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

def handle_missing_values(df, strategy='drop'):
    df_clean = df.copy()
    if strategy == 'drop':
        df_clean = df_clean.dropna()
    elif strategy == 'mean':
        num_cols = df_clean.select_dtypes(include=np.number).columns
        df_clean[num_cols] = df_clean[num_cols].fillna(df_clean[num_cols].mean())
    elif strategy == 'median':
        num_cols = df_clean.select_dtypes(include=np.number).columns
        df_clean[num_cols] = df_clean[num_cols].fillna(df_clean[num_cols].median())
    elif strategy == 'mode':
        for col in df_clean.columns:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
    return df_clean

def encode_categorical(df, method='label'):
    df_encoded = df.copy()
    cat_cols = df_encoded.select_dtypes(exclude=np.number).columns
    
    if method == 'label':
        le = LabelEncoder()
        for col in cat_cols:
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    elif method == 'one-hot':
        df_encoded = pd.get_dummies(df_encoded, columns=cat_cols, drop_first=True)
    return df_encoded

def scale_features(df, target_col=None, method='standard'):
    df_scaled = df.copy()
    num_cols = df_scaled.select_dtypes(include=np.number).columns
    if target_col and target_col in num_cols:
        num_cols = num_cols.drop(target_col)
        
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        return df_scaled
        
    if len(num_cols) > 0:
        df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])
    return df_scaled

def remove_outliers(df, method='iqr', columns=None):
    df_out = df.copy()
    if columns is None:
        columns = df_out.select_dtypes(include=np.number).columns
        
    if method == 'iqr':
        for col in columns:
            Q1 = df_out[col].quantile(0.25)
            Q3 = df_out[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df_out = df_out[(df_out[col] >= lower_bound) & (df_out[col] <= upper_bound)]
    elif method == 'z-score':
        from scipy import stats
        for col in columns:
            z_scores = np.abs(stats.zscore(df_out[col].dropna()))
            df_out = df_out[(z_scores < 3) | df_out[col].isna()]
    return df_out

st.set_page_config(page_title="Preprocessing", page_icon="⚙️", layout="wide")

st.title("⚙️ Data Preprocessing")

if st.session_state.get('df') is None:
    st.warning("Please upload a dataset first in the 'Upload Data' page.")
else:
    df = st.session_state['df']
    df_processed = df.copy()
    
    st.markdown("Configure your preprocessing pipeline below.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("1. Handle Missing Values")
        missing_strategy = st.selectbox("Strategy", ["None", "drop", "mean", "median", "mode"])
        
        st.subheader("2. Outlier Removal")
        outlier_method = st.selectbox("Method", ["None", "iqr", "z-score"])
        
    with col2:
        st.subheader("3. Encode Categorical Variables")
        encode_method = st.selectbox("Method", ["None", "label", "one-hot"])
        
        st.subheader("4. Feature Scaling")
        scale_method = st.selectbox("Method", ["None", "standard", "minmax"])
        
    if st.button("Apply Preprocessing", type="primary"):
        with st.spinner("Processing data..."):
            my_bar = st.progress(0)
            
            # 1. Missing Values
            if missing_strategy != "None":
                df_processed = handle_missing_values(df_processed, strategy=missing_strategy)
            my_bar.progress(25)
            
            # 2. Outliers
            if outlier_method != "None":
                df_processed = remove_outliers(df_processed, method=outlier_method)
            my_bar.progress(50)
            
            # 3. Encoding
            if encode_method != "None":
                df_processed = encode_categorical(df_processed, method=encode_method)
            my_bar.progress(75)
            
            # 4. Scaling
            if scale_method != "None":
                df_processed = scale_features(df_processed, method=scale_method)
            my_bar.progress(100)
            
            st.session_state['df_preprocessed'] = df_processed
            # Reset downstream models
            st.session_state['model'] = None
            
            st.success("Preprocessing completed successfully!")
            
    if st.session_state.get('df_preprocessed') is not None:
        st.subheader("Preprocessed Dataset Preview")
        st.dataframe(st.session_state['df_preprocessed'].head())
        st.write(f"New Shape: {st.session_state['df_preprocessed'].shape}")
        
        # Download processed data
        csv = st.session_state['df_preprocessed'].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Cleaned Dataset (CSV)",
            data=csv,
            file_name='cleaned_data.csv',
            mime='text/csv',
        )
