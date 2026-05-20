import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.decomposition import PCA

def evaluate_classification(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-score': f1, 'Confusion Matrix': cm}

def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R² Score': r2}

def plot_confusion_matrix(cm, labels=None):
    if labels is None:
        labels = [str(i) for i in range(cm.shape[0])]
    fig = ff.create_annotated_heatmap(z=cm, x=labels, y=labels, colorscale='Blues')
    fig.update_layout(title='Confusion Matrix', xaxis_title='Predicted', yaxis_title='Actual')
    st.plotly_chart(fig, use_container_width=True)

def plot_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
        df_imp = df_imp.sort_values(by='Importance', ascending=False).head(10)
        fig = px.bar(df_imp, x='Importance', y='Feature', orientation='h', title='Top Feature Importances')
        fig.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
        df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
        df_imp = df_imp.sort_values(by='Importance', ascending=False).head(10)
        fig = px.bar(df_imp, x='Importance', y='Feature', orientation='h', title='Top Feature Importances (Absolute Coefficients)')
        fig.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Feature importance is not available for this model.")

def plot_pca_clusters(X, labels):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    df_pca = pd.DataFrame({'PCA1': X_pca[:, 0], 'PCA2': X_pca[:, 1], 'Cluster': [str(l) for l in labels]})
    fig = px.scatter(df_pca, x='PCA1', y='PCA2', color='Cluster', title='2D PCA Cluster Visualization')
    st.plotly_chart(fig, use_container_width=True)

def evaluate_clustering(X, labels):
    if len(set(labels)) > 1:
        sil_score = silhouette_score(X, labels)
    else:
        sil_score = "N/A (Only 1 cluster found)"
    return {'Silhouette Score': sil_score}

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")

st.title("📈 Model Evaluation")

if st.session_state.get('model') is None:
    st.warning("Please train a model first in the 'Model Training' page.")
else:
    model_type = st.session_state['model_type']
    model = st.session_state['model']
    
    if model_type in ["Classification", "Regression"]:
        y_test = st.session_state['y_test']
        y_pred = st.session_state['y_pred']
        X_test = st.session_state['X_test']
        features = st.session_state['features']
        
        st.header(f"{model_type} Results")
        
        if model_type == "Classification":
            metrics = evaluate_classification(y_test, y_pred)
            cm = metrics.pop('Confusion Matrix')
            
            cols = st.columns(len(metrics))
            for i, (k, v) in enumerate(metrics.items()):
                cols[i].metric(k, round(v, 4))
                
            col1, col2 = st.columns(2)
            with col1:
                plot_confusion_matrix(cm)
            with col2:
                plot_feature_importance(model, features)
                
            # Smart Insight
            st.markdown("### 💡 Smart Insight")
            if hasattr(model, 'predict_proba'):
                try:
                    probs = model.predict_proba(X_test)
                    st.info("Probability scores are available. Consider identifying 'students at risk' by analyzing the lowest probability deciles for success classes.")
                except:
                    pass
                
        elif model_type == "Regression":
            metrics = evaluate_regression(y_test, y_pred)
            cols = st.columns(len(metrics))
            for i, (k, v) in enumerate(metrics.items()):
                cols[i].metric(k, round(v, 4))
                
            col1, col2 = st.columns(2)
            with col1:
                import plotly.express as px
                fig = px.scatter(x=y_test, y=y_pred, labels={'x': 'Actual', 'y': 'Predicted'}, title='Actual vs Predicted')
                fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(), x1=y_test.max(), y1=y_test.max(), line=dict(color="red", dash="dash"))
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                plot_feature_importance(model, features)
                
    else: # Clustering
        X = st.session_state['cluster_data']
        labels = st.session_state['cluster_labels']
        
        st.header("Clustering Results")
        metrics = evaluate_clustering(X, labels)
        for k, v in metrics.items():
            st.metric(k, v if isinstance(v, str) else round(v, 4))
            
        plot_pca_clusters(X, labels)

    st.markdown("---")
    st.subheader("📥 Downloads")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_path = os.path.join("models", "saved_model.pkl")
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                st.download_button("Download Trained Model (.pkl)", f, file_name="saved_model.pkl")
                
    with col2:
        if model_type in ["Classification", "Regression"]:
            results_df = X_test.copy()
            results_df['Actual'] = y_test
            results_df['Predicted'] = y_pred
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions (CSV)", csv, file_name="predictions.csv", mime="text/csv")
        else:
            results_df = st.session_state['cluster_data'].copy()
            results_df['Cluster'] = st.session_state['cluster_labels']
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Clustered Data (CSV)", csv, file_name="clusters.csv", mime="text/csv")
