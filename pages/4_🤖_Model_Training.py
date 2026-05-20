import streamlit as st
import joblib
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN
try:
    import xgboost as xgb
except ImportError:
    xgb = None

def split_data(df, target_col, test_size=0.2):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=42)

def train_classification_model(X_train, y_train, model_name):
    if model_name == 'Logistic Regression':
        model = LogisticRegression(max_iter=1000)
    elif model_name == 'Random Forest':
        model = RandomForestClassifier(random_state=42)
    elif model_name == 'KNN':
        model = KNeighborsClassifier()
    elif model_name == 'SVM':
        model = SVC(probability=True, random_state=42)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X_train, y_train)
    return model

def train_regression_model(X_train, y_train, model_name):
    if model_name == 'Linear Regression':
        model = LinearRegression()
    elif model_name == 'Random Forest Regressor':
        model = RandomForestRegressor(random_state=42)
    elif model_name == 'XGBoost':
        if xgb is None:
            raise ImportError("XGBoost is not installed.")
        model = xgb.XGBRegressor(random_state=42)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X_train, y_train)
    return model

def train_clustering_model(df, features, model_name, n_clusters=3):
    X = df[features]
    if model_name == 'KMeans':
        model = KMeans(n_clusters=n_clusters, random_state=42)
        labels = model.fit_predict(X)
    elif model_name == 'DBSCAN':
        model = DBSCAN(eps=0.5, min_samples=5)
        labels = model.fit_predict(X)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model, labels


st.set_page_config(page_title="Model Training", page_icon="🤖", layout="wide")

st.title("🤖 Model Training")

if st.session_state.get('df_preprocessed') is None:
    st.warning("Please preprocess the dataset first in the 'Preprocessing' page.")
else:
    df = st.session_state['df_preprocessed']
    
    st.sidebar.header("Configuration")
    problem_type = st.sidebar.selectbox("Problem Type", ["Classification", "Regression", "Clustering"])
    st.session_state['problem_type'] = problem_type
    
    if problem_type in ["Classification", "Regression"]:
        target_col = st.sidebar.selectbox("Target Column", df.columns)
        features = st.sidebar.multiselect("Features", [c for c in df.columns if c != target_col], default=[c for c in df.columns if c != target_col])
        test_size = st.sidebar.slider("Test Size Split", 0.1, 0.5, 0.2)
        
        if problem_type == "Classification":
            model_name = st.sidebar.selectbox("Model", ["Logistic Regression", "Random Forest", "KNN", "SVM"])
        else:
            model_name = st.sidebar.selectbox("Model", ["Linear Regression", "Random Forest Regressor", "XGBoost"])
            
    else: # Clustering
        features = st.sidebar.multiselect("Features for Clustering", df.columns, default=list(df.columns))
        model_name = st.sidebar.selectbox("Model", ["KMeans", "DBSCAN"])
        if model_name == "KMeans":
            n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 3)

    if st.button("Train Model", type="primary"):
        if not features:
            st.error("Please select at least one feature.")
        else:
            with st.spinner("Training model..."):
                try:
                    if problem_type in ["Classification", "Regression"]:
                        df_subset = df[features + [target_col]].dropna()
                        X_train, X_test, y_train, y_test = split_data(df_subset, target_col, test_size)
                        
                        if problem_type == "Classification":
                            model = train_classification_model(X_train, y_train, model_name)
                        else:
                            model = train_regression_model(X_train, y_train, model_name)
                            
                        y_pred = model.predict(X_test)
                        
                        st.session_state['model'] = model
                        st.session_state['model_type'] = problem_type
                        st.session_state['X_test'] = X_test
                        st.session_state['y_test'] = y_test
                        st.session_state['y_pred'] = y_pred
                        st.session_state['target_col'] = target_col
                        st.session_state['features'] = features
                        
                    else: # Clustering
                        df_subset = df[features].dropna()
                        if model_name == "KMeans":
                            model, labels = train_clustering_model(df_subset, features, model_name, n_clusters)
                        else:
                            model, labels = train_clustering_model(df_subset, features, model_name)
                            
                        st.session_state['model'] = model
                        st.session_state['model_type'] = problem_type
                        st.session_state['cluster_labels'] = labels
                        st.session_state['cluster_data'] = df_subset
                        st.session_state['features'] = features

                    # Save model
                    os.makedirs("models", exist_ok=True)
                    model_path = os.path.join("models", "saved_model.pkl")
                    joblib.dump(model, model_path)
                    
                    st.success("Model trained successfully!")
                    st.info("Navigate to the 'Evaluation' page to see the results.")
                    
                except Exception as e:
                    st.error(f"Error during training: {str(e)}")
