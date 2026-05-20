import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot_line(df, x_col, y_col):
    fig = px.line(df, x=x_col, y=y_col, title=f'Line Plot: {y_col} over {x_col}')
    st.plotly_chart(fig, use_container_width=True)

def plot_scatter(df, x_col, y_col, color_col=None):
    fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f'Scatter Plot: {x_col} vs {y_col}')
    st.plotly_chart(fig, use_container_width=True)

def plot_box(df, y_col, x_col=None):
    fig = px.box(df, x=x_col, y=y_col, title=f'Box Plot of {y_col}' + (f' by {x_col}' if x_col else ''))
    st.plotly_chart(fig, use_container_width=True)

def plot_heatmap(df):
    num_df = df.select_dtypes(include=np.number)
    if num_df.empty:
        st.warning("No numerical columns for correlation heatmap.")
        return
    corr = num_df.corr()
    fig = px.imshow(corr, text_auto=True, aspect="auto", title='Correlation Heatmap', color_continuous_scale='RdBu_r')
    st.plotly_chart(fig, use_container_width=True)

def plot_count(df, col):
    fig = px.histogram(df, x=col, title=f'Count Plot of {col}')
    st.plotly_chart(fig, use_container_width=True)

st.set_page_config(page_title="EDA & Visualization", page_icon="📊", layout="wide")

st.title("📊 EDA & Visualization")

if st.session_state.get('df') is None:
    st.warning("Please upload a dataset first in the 'Upload Data' page.")
else:
    df = st.session_state['df']
    
    st.header("Interactive Data Exploration")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Correlation Heatmap", "Scatter Plot", "Box Plot", "Count Plot", "Line Plot"])
    
    columns = list(df.columns)
    
    with tab1:
        st.subheader("Correlation Matrix")
        plot_heatmap(df)
        
        # Smart Insight
        st.markdown("### 💡 Smart Insight")
        num_df = df.select_dtypes(include=['number'])
        if not num_df.empty and num_df.shape[1] > 1:
            target_col = st.selectbox("Select Target Column to see correlations", num_df.columns, key='heatmap_target')
            correlations = num_df.corr()[target_col].sort_values(ascending=False).drop(target_col)
            st.write(f"**Top 5 most correlated features with {target_col}:**")
            st.dataframe(correlations.head(5).to_frame(name='Correlation'))
        else:
            st.info("Not enough numerical columns for correlation insights.")
            
    with tab2:
        st.subheader("Feature vs Feature Scatter Plot")
        col1, col2, col3 = st.columns(3)
        with col1:
            x_scatter = st.selectbox("X-axis", columns, index=0, key='scatter_x')
        with col2:
            y_scatter = st.selectbox("Y-axis", columns, index=min(1, len(columns)-1), key='scatter_y')
        with col3:
            color_scatter = st.selectbox("Color (Optional)", ['None'] + columns, index=0, key='scatter_color')
        
        c = None if color_scatter == 'None' else color_scatter
        plot_scatter(df, x_scatter, y_scatter, color_col=c)

    with tab3:
        st.subheader("Outlier Detection (Box Plot)")
        num_cols = df.select_dtypes(include='number').columns.tolist()
        if num_cols:
            col1, col2 = st.columns(2)
            with col1:
                y_box = st.selectbox("Numerical Feature", num_cols, key='box_y')
            with col2:
                x_box = st.selectbox("Group By (Optional)", ['None'] + columns, key='box_x')
                
            x_val = None if x_box == 'None' else x_box
            plot_box(df, y_box, x_col=x_val)
        else:
            st.info("No numerical columns found for box plot.")

    with tab4:
        st.subheader("Categorical Distribution (Count Plot)")
        col_count = st.selectbox("Select Column", columns, key='count_col')
        plot_count(df, col_count)
        
    with tab5:
        st.subheader("Trend Visualization (Line Plot)")
        num_cols = df.select_dtypes(include='number').columns.tolist()
        if num_cols:
            col1, col2 = st.columns(2)
            with col1:
                x_line = st.selectbox("X-axis (e.g., Time/Index)", columns, key='line_x')
            with col2:
                y_line = st.selectbox("Y-axis", num_cols, key='line_y')
            plot_line(df, x_line, y_line)
        else:
            st.info("No numerical columns found for line plot.")
