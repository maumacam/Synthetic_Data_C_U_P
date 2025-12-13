"""
Synthetic Data Generation and Modeling Streamlit App
A comprehensive application for generating synthetic datasets, performing EDA,
feature engineering, modeling, and evaluation.
"""

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Suppress NumPy experimental build warnings
import os
os.environ['PYTHONWARNINGS'] = 'ignore'

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Import scipy separately to handle the _lazywhere issue
try:
    from scipy._lib._util import _lazywhere
except ImportError:
    # Create a fallback for _lazywhere if not available
    def _lazywhere(cond, arrays, f, fillvalue=None):
        if fillvalue is None:
            fillvalue = np.nan
        result = np.full_like(arrays[0], fillvalue)
        mask = cond(*arrays)
        result[mask] = f(*[arr[mask] for arr in arrays])
        return result

from sklearn.datasets import make_regression, make_classification
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, confusion_matrix,
    classification_report
)

# Helper function to safely display DataFrames - FIXED: Handles Styler objects
def safe_dataframe(df, **kwargs):
    """
    Safely display DataFrame by ensuring proper data types for Arrow serialization
    """
    # Check if it's a Styler object
    if hasattr(df, 'data'):
        # It's a Styler object, get the underlying DataFrame
        df_copy = df.data.copy()
    else:
        # It's a regular DataFrame
        df_copy = df.copy()
    
    # Convert any object columns with numeric data to proper numeric types
    for col in df_copy.columns:
        if df_copy[col].dtype == 'object':
            try:
                df_copy[col] = pd.to_numeric(df_copy[col], errors='ignore')
            except:
                pass
    
    # Apply formatting if it was a Styler object
    if hasattr(df, '_display_funcs') and isinstance(df, pd.io.formats.style.Styler):
        # Recreate formatting for numeric columns
        formatted_df = df_copy.copy()
        for col in formatted_df.columns:
            if pd.api.types.is_numeric_dtype(formatted_df[col]):
                # Apply basic formatting for display
                formatted_df[col] = formatted_df[col].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else x)
        return st.dataframe(formatted_df, **kwargs)
    
    return st.dataframe(df_copy, **kwargs)

# Page configuration
st.set_page_config(
    page_title="SynthData AI • Smart Data Modeling",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI - FIXED: Better visibility for all elements
st.markdown("""
    <style>
    /* Main styles */
    .main-header {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        padding: 0.5rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    .section-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
    }
    
    .subsection-header {
        font-size: 1.4rem;
        font-weight: 600;
        color: #34495e;
        margin-top: 1.2rem;
        margin-bottom: 0.8rem;
    }
    
    /* Card styles - FIXED: Better contrast */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.5rem;
        color: white !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
    }
    
    .metric-card * {
        color: white !important;
    }
    
    .info-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        color: #333333 !important;
        border: 1px solid #e9ecef;
    }
    
    .info-card * {
        color: #333333 !important;
    }
    
    .result-card {
        background: #ffffff;
        border-radius: 10px;
        padding: 1.2rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        color: #333333 !important;
        border: 1px solid #d4edda;
    }
    
    .result-card * {
        color: #333333 !important;
    }
    
    .success-card {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        color: #155724 !important;
    }
    
    .warning-card {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        color: #856404 !important;
    }
    
    /* Button styles */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
    }
    
    /* Sidebar styles */
    .sidebar-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    
    /* Progress bar */
    .progress-container {
        background: #e9ecef;
        border-radius: 10px;
        margin: 1rem 0;
        padding: 0.5rem;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: #f8f9fa;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        border: 1px solid #dee2e6;
    }
    
    .stTabs [aria-selected="true"] {
        background: #3498db !important;
        color: white !important;
        font-weight: 600;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #dee2e6;
    }
    
    /* Fix for Streamlit metric component in dark cards */
    div[data-testid="stMetricValue"] {
        color: white !important;
    }
    
    div[data-testid="stMetricLabel"] {
        color: rgba(255, 255, 255, 0.9) !important;
    }
    
    /* Fix for text visibility in tables */
    .stDataFrame {
        color: #333333 !important;
    }
    
    /* Fix for all text elements */
    .stMarkdown, .stText, .stWrite {
        color: #333333 !important;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'current_step' not in st.session_state:
    st.session_state.current_step = 1

# ============================================================================
# SYNTHETIC DATA GENERATION
# ============================================================================

def generate_synthetic_data(n_samples, mean, std_dev, noise_level, problem_type):
    """
    Generate synthetic dataset with known properties
    """
    np.random.seed(42)
    
    if problem_type == "Regression":
        # Generate regression data
        X, y = make_regression(
            n_samples=n_samples,
            n_features=3,
            n_informative=2,
            noise=noise_level,
            random_state=42
        )
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2', 'Feature_3'])
        
        # Add continuous variable with custom mean and std
        df['Continuous_Var'] = np.random.normal(mean, std_dev, n_samples)
        
        # Add categorical variable
        categories = ['Category_A', 'Category_B', 'Category_C', 'Category_D']
        df['Categorical_Var'] = np.random.choice(categories, n_samples)
        
        # Create target with known correlation
        df['Target'] = (
            0.5 * df['Feature_1'] + 
            0.3 * df['Feature_2'] + 
            0.2 * df['Continuous_Var'] + 
            np.random.normal(0, noise_level, n_samples)
        )
        
    else:  # Classification
        # Generate classification data
        X, y = make_classification(
            n_samples=n_samples,
            n_features=3,
            n_informative=2,
            n_redundant=1,
            n_classes=2,
            flip_y=noise_level/100,
            random_state=42
        )
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2', 'Feature_3'])
        
        # Add continuous variable with custom mean and std
        df['Continuous_Var'] = np.random.normal(mean, std_dev, n_samples)
        
        # Add categorical variable
        categories = ['Category_A', 'Category_B', 'Category_C', 'Category_D']
        df['Categorical_Var'] = np.random.choice(categories, n_samples)
        
        # Binary target
        df['Target'] = y
    
    return df

# ============================================================================
# EXPLORATORY DATA ANALYSIS
# ============================================================================

def display_summary_statistics(df):
    """Display summary statistics"""
    st.markdown('<p class="subsection-header">📈 Summary Statistics</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.write("**Numerical Features Summary**")
        safe_dataframe(df.describe(), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.write("**Dataset Overview**")
        
        metrics_col1, metrics_col2 = st.columns(2)
        with metrics_col1:
            st.metric("Rows", f"{df.shape[0]:,}")
            st.metric("Missing Values", df.isnull().sum().sum())
        
        with metrics_col2:
            st.metric("Columns", df.shape[1])
            st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        st.write("**Data Types:**")
        dtype_counts = df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            st.write(f"• {dtype}: {count}")
        st.markdown('</div>', unsafe_allow_html=True)

def display_correlation_matrix(df):
    """Display correlation matrix"""
    st.markdown('<p class="subsection-header">🔗 Correlation Matrix</p>', unsafe_allow_html=True)
    
    # Select only numerical columns
    numerical_df = df.select_dtypes(include=[np.number])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numerical_df.corr(), annot=True, cmap='RdBu_r', 
                center=0, fmt='.2f', ax=ax, square=True, linewidths=0.5)
    ax.set_title('Feature Correlations', fontsize=14, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

def display_distribution_plots(df):
    """Display distribution plots for all numerical features"""
    st.markdown('<p class="subsection-header">📊 Distribution Plots</p>', unsafe_allow_html=True)
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    # Create tabs for different visualization types
    tab1, tab2 = st.tabs(["Histograms", "Box Plots"])
    
    with tab1:
        # Create subplots for histograms
        n_cols = 3
        n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for idx, col in enumerate(numerical_cols):
            if idx < len(axes):
                axes[idx].hist(df[col], bins=30, edgecolor='white', alpha=0.8, 
                             color=plt.cm.viridis(idx/len(numerical_cols)))
                axes[idx].set_title(f'{col}', fontweight='bold')
                axes[idx].set_xlabel('Value')
                axes[idx].set_ylabel('Frequency')
                axes[idx].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    with tab2:
        # Create subplots for box plots
        n_cols = 2
        n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for idx, col in enumerate(numerical_cols):
            if idx < len(axes):
                bp = axes[idx].boxplot(df[col], patch_artist=True)
                bp['boxes'][0].set_facecolor(plt.cm.Set2(idx/len(numerical_cols)))
                axes[idx].set_title(f'{col}', fontweight='bold')
                axes[idx].set_ylabel('Value')
                axes[idx].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(len(numerical_cols), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

def display_scatter_plots(df):
    """Display scatter plots of features vs target - FIXED: Removed trendline to avoid _lazywhere error"""
    st.markdown('<p class="subsection-header">🎯 Features vs Target Relationship</p>', unsafe_allow_html=True)
    
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                      if col != 'Target']
    
    # Create interactive scatter plots using plotly WITHOUT trendline
    cols_per_row = 2
    for i in range(0, len(numerical_cols), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(numerical_cols[i:i+cols_per_row]):
            if j < len(cols):
                with cols[j]:
                    fig = px.scatter(df, x=col, y='Target', 
                                    title=f'{col} vs Target',
                                    labels={col: col, 'Target': 'Target'},
                                    color_discrete_sequence=['#3498db'])
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def perform_feature_engineering(df, encode_categorical, scaling_method):
    """
    Perform feature engineering on the dataset
    """
    df_processed = df.copy()
    
    # Encode categorical variables
    if encode_categorical and 'Categorical_Var' in df_processed.columns:
        le = LabelEncoder()
        df_processed['Categorical_Var_Encoded'] = le.fit_transform(
            df_processed['Categorical_Var']
        )
        df_processed = df_processed.drop('Categorical_Var', axis=1)
        st.markdown('<div class="success-card">✅ Categorical variables encoded successfully</div>', 
                   unsafe_allow_html=True)
    
    # Scaling
    if scaling_method != "None":
        numerical_cols = [col for col in df_processed.select_dtypes(
            include=[np.number]).columns if col != 'Target']
        
        if scaling_method == "StandardScaler":
            scaler = StandardScaler()
            scaler_name = "Standard Scaler (Z-score normalization)"
        else:  # MinMaxScaler
            scaler = MinMaxScaler()
            scaler_name = "Min-Max Scaler (0-1 normalization)"
        
        df_processed[numerical_cols] = scaler.fit_transform(
            df_processed[numerical_cols]
        )
        st.markdown(f'<div class="success-card">✅ Features scaled using {scaler_name}</div>', 
                   unsafe_allow_html=True)
    
    return df_processed

# ============================================================================
# MODELING
# ============================================================================

def train_model(df, model_type, problem_type, test_size):
    """
    Train the selected model
    """
    # Prepare features and target
    X = df.drop('Target', axis=1)
    y = df['Target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Select and train model
    if problem_type == "Regression":
        if model_type == "Linear Regression":
            model = LinearRegression()
        else:  # Random Forest
            model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:  # Classification
        if model_type == "Logistic Regression":
            model = LogisticRegression(random_state=42, max_iter=1000)
        else:  # Random Forest
            model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    model.fit(X_train, y_train)
    
    return model, X_train, X_test, y_train, y_test

def display_model_summary(model, model_type, X_train):
    """
    Display model summary and parameters
    """
    st.markdown('<p class="subsection-header">📋 Model Summary</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.write("**Model Details**")
        st.write(f"**Type:** {model_type}")
        
        if "Random Forest" in model_type:
            st.write(f"**Estimators:** {model.n_estimators}")
            st.write(f"**Max Depth:** {model.max_depth}")
        elif "Linear" in model_type:
            st.write(f"**Intercept:** {model.intercept_:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        if model_type == "Linear Regression":
            st.markdown('<div class="info-card">', unsafe_allow_html=True)
            st.write("**Model Coefficients**")
            coef_df = pd.DataFrame({
                'Feature': X_train.columns,
                'Coefficient': model.coef_,
                'Abs_Coefficient': abs(model.coef_)
            }).sort_values('Abs_Coefficient', ascending=False)
            safe_dataframe(coef_df.drop('Abs_Coefficient', axis=1), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        elif model_type == "Logistic Regression":
            st.markdown('<div class="info-card">', unsafe_allow_html=True)
            st.write("**Model Coefficients**")
            coef_df = pd.DataFrame({
                'Feature': X_train.columns,
                'Coefficient': model.coef_[0],
                'Abs_Coefficient': abs(model.coef_[0])
            }).sort_values('Abs_Coefficient', ascending=False)
            safe_dataframe(coef_df.drop('Abs_Coefficient', axis=1), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        else:  # Random Forest
            st.markdown('<div class="info-card">', unsafe_allow_html=True)
            st.write("**Feature Importances**")
            importance_df = pd.DataFrame({
                'Feature': X_train.columns,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            safe_dataframe(importance_df, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Plot feature importances
            fig = px.bar(importance_df, x='Importance', y='Feature', 
                         orientation='h', title='Feature Importances',
                         color='Importance', color_continuous_scale='viridis')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SIMULATION & PREDICTION
# ============================================================================

def display_predictions(model, X_test, y_test, problem_type):
    """
    Display predictions vs actual values - FIXED: Formatting without Styler objects
    """
    st.markdown('<p class="subsection-header">🔮 Predictions Analysis</p>', unsafe_allow_html=True)
    
    y_pred = model.predict(X_test)
    
    if problem_type == "Regression":
        # Create prediction comparison DataFrame
        results_df = pd.DataFrame({
            'Actual': y_test,
            'Predicted': y_pred,
            'Residual': y_test - y_pred,
            'Error_Percentage': abs((y_test - y_pred) / y_test * 100)
        })
        
        # Display metrics in cards - FIXED: Using result-card for better visibility
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Mean Error", f"{results_df['Residual'].mean():.4f}")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Std Error", f"{results_df['Residual'].std():.4f}")
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Max Error", f"{abs(results_df['Residual']).max():.4f}")
            st.markdown('</div>', unsafe_allow_html=True)
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Mean % Error", f"{results_df['Error_Percentage'].mean():.2f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Format the DataFrame for display - FIXED: Manual formatting instead of Styler
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.write("**Sample Predictions:**")
        
        # Create a formatted copy for display
        display_df = results_df.head(10).copy()
        for col in ['Actual', 'Predicted', 'Residual']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")
        display_df['Error_Percentage'] = display_df['Error_Percentage'].apply(lambda x: f"{x:.2f}%")
        
        safe_dataframe(display_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Visualization tabs
        tab1, tab2, tab3 = st.tabs(["Predicted vs Actual", "Residuals", "Error Distribution"])
        
        with tab1:
            fig1 = px.scatter(results_df, x='Actual', y='Predicted',
                             title='Predicted vs Actual Values',
                             labels={'Actual': 'Actual Values', 
                                    'Predicted': 'Predicted Values'},
                             color='Error_Percentage',
                             color_continuous_scale='RdYlBu_r')
            fig1.add_trace(go.Scatter(x=[results_df['Actual'].min(), 
                                         results_df['Actual'].max()],
                                     y=[results_df['Actual'].min(), 
                                        results_df['Actual'].max()],
                                     mode='lines', name='Perfect Fit',
                                     line=dict(color='red', dash='dash')))
            fig1.update_layout(height=500)
            st.plotly_chart(fig1, use_container_width=True)
        
        with tab2:
            fig2 = px.scatter(results_df, x='Predicted', y='Residual',
                             title='Residual Plot',
                             labels={'Predicted': 'Predicted Values', 
                                    'Residual': 'Residuals'},
                             color='Error_Percentage',
                             color_continuous_scale='RdYlBu_r')
            fig2.add_hline(y=0, line_dash="dash", line_color="red")
            fig2.update_layout(height=500)
            st.plotly_chart(fig2, use_container_width=True)
        
        with tab3:
            fig3 = px.histogram(results_df, x='Residual', 
                               title='Residual Distribution',
                               nbins=30,
                               color_discrete_sequence=['#3498db'])
            fig3.update_layout(height=400)
            st.plotly_chart(fig3, use_container_width=True)
        
    else:  # Classification
        # Prediction probabilities (if available)
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)
            results_df = pd.DataFrame({
                'Actual': y_test,
                'Predicted': y_pred,
                'Probability_Class_0': y_pred_proba[:, 0],
                'Probability_Class_1': y_pred_proba[:, 1],
                'Correct': y_test == y_pred
            })
        else:
            results_df = pd.DataFrame({
                'Actual': y_test,
                'Predicted': y_pred,
                'Correct': y_test == y_pred
            })
        
        # Display accuracy summary
        accuracy = (results_df['Correct'].sum() / len(results_df)) * 100
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Accuracy", f"{accuracy:.2f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Correct Predictions", f"{results_df['Correct'].sum()}/{len(results_df)}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.write("**Sample Predictions:**")
        safe_dataframe(results_df.head(10), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Confusion Matrix with enhanced visualization
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   square=True, linewidths=0.5, linecolor='gray',
                   cbar_kws={'shrink': 0.8})
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xticklabels(['Class 0', 'Class 1'])
        ax.set_yticklabels(['Class 0', 'Class 1'])
        st.pyplot(fig)
        plt.close()

# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test, problem_type, known_properties):
    """
    Evaluate model performance and compare with known properties
    """
    st.markdown('<p class="subsection-header">📊 Model Performance Evaluation</p>', unsafe_allow_html=True)
    
    y_pred = model.predict(X_test)
    
    if problem_type == "Regression":
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Store metrics in session state for later use
        st.session_state.r2 = r2
        st.session_state.rmse = rmse
        st.session_state.mae = mae
        
        # Display metrics in styled cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("RMSE", f"{rmse:.4f}")
            st.caption("Lower is better")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("MAE", f"{mae:.4f}")
            st.caption("Lower is better")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown(f'<div class="metric-card">', unsafe_allow_html=True)
            st.metric("R² Score", f"{r2:.4f}")
            st.caption("Higher is better (0-1)")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Performance interpretation
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.write("**📈 Performance Analysis**")
        
        if r2 > 0.9:
            st.success(f"🎯 **Outstanding Performance!** The model explains {r2*100:.1f}% of the variance. Excellent fit to the data.")
        elif r2 > 0.7:
            st.info(f"✅ **Strong Performance.** The model explains {r2*100:.1f}% of the variance. Good predictive capability.")
        elif r2 > 0.5:
            st.warning(f"⚠️ **Moderate Performance.** The model explains {r2*100:.1f}% of the variance. Room for improvement.")
        else:
            st.error(f"❌ **Poor Performance.** The model explains only {r2*100:.1f}% of the variance. Consider feature engineering or different model.")
        
        st.write(f"**Average Absolute Error:** {mae:.4f}")
        st.write(f"**Root Mean Squared Error:** {rmse:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)
        
    else:  # Classification
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Store metrics in session state
        st.session_state.accuracy = accuracy
        st.session_state.precision = precision
        st.session_state.recall = recall
        
        # Display metrics in styled cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Accuracy", f"{accuracy:.4f}")
            st.caption("Overall correctness")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Precision", f"{precision:.4f}")
            st.caption("Positive predictive value")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Recall", f"{recall:.4f}")
            st.caption("Sensitivity/True Positive Rate")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("F1-Score", f"{f1:.4f}")
            st.caption("Balance of precision & recall")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Classification report - FIXED: Manual formatting
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.write("**📋 Detailed Classification Report**")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        
        # Format numeric columns
        formatted_report = report_df.copy()
        for col in formatted_report.columns:
            if pd.api.types.is_numeric_dtype(formatted_report[col]):
                formatted_report[col] = formatted_report[col].apply(lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else x)
        
        safe_dataframe(formatted_report, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Performance interpretation
        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.write("**📊 Performance Analysis**")
        
        if accuracy > 0.95:
            st.success(f"🎯 **Exceptional Classifier!** Accuracy: {accuracy*100:.1f}% - Excellent separation of classes.")
        elif accuracy > 0.85:
            st.info(f"✅ **Strong Classifier.** Accuracy: {accuracy*100:.1f}% - Reliable predictions.")
        elif accuracy > 0.7:
            st.warning(f"⚠️ **Moderate Classifier.** Accuracy: {accuracy*100:.1f}% - Could be improved.")
        else:
            st.error(f"❌ **Weak Classifier.** Accuracy: {accuracy*100:.1f}% - Needs significant improvement.")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Known properties comparison
    st.markdown('<div class="warning-card">', unsafe_allow_html=True)
    st.write("**🎯 Comparison with Ground Truth**")
    st.write("The synthetic data was generated with these known properties:")
    st.write(known_properties)
    
    if problem_type == "Regression":
        if r2 > 0.7:
            st.success("✅ **Excellent!** The model successfully captured the underlying relationships in the synthetic data.")
        else:
            st.warning("⚠️ **Partial Capture.** The model captured some relationships but may need refinement.")
    else:
        if accuracy > 0.85:
            st.success("✅ **Excellent!** The model successfully learned the classification patterns.")
        else:
            st.warning("⚠️ **Partial Learning.** The model captured some patterns but may need tuning.")
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header with gradient
    st.markdown('<p class="main-header">🤖 SynthData AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Smart Synthetic Data Generation & Modeling Platform</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Progress tracker
    if st.session_state.data_generated or st.session_state.model_trained:
        st.markdown("### 🔄 Workflow Progress")
        cols = st.columns(5)
        steps = ["Data Generation", "EDA", "Feature Engineering", "Model Training", "Evaluation"]
        
        for idx, (col, step) in enumerate(zip(cols, steps)):
            with col:
                if idx == 0:
                    status = "✅" if st.session_state.data_generated else "⏳"
                elif idx < 4:
                    status = "✅" if st.session_state.data_generated else "⏳"
                else:
                    status = "✅" if st.session_state.model_trained else "⏳"
                
                if ((idx == 0 and st.session_state.data_generated) or 
                    (idx == 4 and st.session_state.model_trained)):
                    st.markdown(f'<div style="text-align: center; padding: 10px; background: #e8f4fd; border-radius: 10px; border: 2px solid #3498db; color: #333333;">'
                               f'<strong>{status}</strong><br>{step}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div style="text-align: center; padding: 10px; background: #f8f9fa; border-radius: 10px; color: #333333;">'
                               f'<strong>{status}</strong><br>{step}</div>', unsafe_allow_html=True)
    
    # Sidebar controls
    with st.sidebar:
        st.markdown('<p class="sidebar-header">⚙️ Control Panel</p>', unsafe_allow_html=True)
        st.markdown("---")
        
        # ====================================================================
        # 1. DATA GENERATION SECTION
        # ====================================================================
        st.markdown("### 1️⃣ **Data Generation**")
        
        with st.container():
            st.markdown("**Problem Type**")
            problem_type = st.selectbox(
                "Select problem type",
                ["Regression", "Classification"],
                label_visibility="collapsed"
            )
            
            col1, col2 = st.columns(2)
            with col1:
                n_samples = st.number_input(
                    "Samples",
                    min_value=100,
                    max_value=10000,
                    value=1000,
                    step=100
                )
            
            with col2:
                test_size = st.slider(
                    "Test Size %",
                    min_value=10,
                    max_value=50,
                    value=20,
                    step=5
                )
        
        with st.expander("Advanced Settings", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                mean = st.slider(
                    "Mean",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0,
                    step=5.0
                )
            
            with col2:
                std_dev = st.slider(
                    "Std Dev",
                    min_value=1.0,
                    max_value=50.0,
                    value=10.0,
                    step=1.0
                )
            
            noise_level = st.slider(
                "Noise Level",
                min_value=0.0,
                max_value=50.0,
                value=10.0,
                step=1.0,
                help="Higher values = more randomness"
            )
        
        if st.button("🎲 **Generate Dataset**", use_container_width=True, type="primary"):
            with st.spinner("Creating synthetic dataset..."):
                st.session_state.df = generate_synthetic_data(
                    n_samples, mean, std_dev, noise_level, problem_type
                )
                st.session_state.data_generated = True
                st.session_state.model_trained = False
                st.session_state.problem_type = problem_type
                st.success("✅ Dataset generated!")
                st.rerun()
        
        st.markdown("---")
        
        # ====================================================================
        # 2. FEATURE ENGINEERING SECTION
        # ====================================================================
        st.markdown("### 2️⃣ **Feature Engineering**")
        
        encode_categorical = st.checkbox(
            "Encode Categorical",
            value=True,
            help="Convert categorical variables to numerical"
        )
        
        scaling_method = st.selectbox(
            "Scaling Method",
            ["None", "StandardScaler", "MinMaxScaler"],
            help="Normalize feature scales"
        )
        
        st.markdown("---")
        
        # ====================================================================
        # 3. MODELING SECTION
        # ====================================================================
        st.markdown("### 3️⃣ **Modeling**")
        
        if problem_type == "Regression":
            model_type = st.selectbox(
                "Model Type",
                ["Linear Regression", "Random Forest Regressor"],
                help="Choose regression algorithm"
            )
        else:
            model_type = st.selectbox(
                "Model Type",
                ["Logistic Regression", "Random Forest Classifier"],
                help="Choose classification algorithm"
            )
        
        if st.button("🚀 **Train Model**", use_container_width=True, type="primary"):
            if st.session_state.data_generated:
                with st.spinner("Training model..."):
                    # Apply feature engineering
                    df_processed = perform_feature_engineering(
                        st.session_state.df,
                        encode_categorical,
                        scaling_method
                    )
                    
                    # Train model
                    model, X_train, X_test, y_train, y_test = train_model(
                        df_processed, model_type, problem_type, test_size/100
                    )
                    
                    # Store in session state
                    st.session_state.model = model
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.model_trained = True
                    st.session_state.model_type = model_type
                    
                    st.success("✅ Model trained successfully!")
                    st.rerun()
            else:
                st.error("⚠️ Please generate data first!")
    
    # ========================================================================
    # MAIN CONTENT AREA
    # ========================================================================
    
    if st.session_state.data_generated:
        # Quick stats banner - FIXED: Using proper containers for visibility
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown('<div class="info-card" style="padding: 1rem; text-align: center;">', unsafe_allow_html=True)
            st.metric("Dataset Size", f"{st.session_state.df.shape[0]:,} rows")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="info-card" style="padding: 1rem; text-align: center;">', unsafe_allow_html=True)
            st.metric("Features", st.session_state.df.shape[1] - 1)
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="info-card" style="padding: 1rem; text-align: center;">', unsafe_allow_html=True)
            st.metric("Problem Type", st.session_state.problem_type)
            st.markdown('</div>', unsafe_allow_html=True)
        with col4:
            st.markdown('<div class="info-card" style="padding: 1rem; text-align: center;">', unsafe_allow_html=True)
            if st.session_state.model_trained:
                st.metric("Model Status", "✅ Trained")
            else:
                st.metric("Model Status", "⏳ Ready")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Raw data section
        with st.expander("📁 **Dataset Preview & Download**", expanded=False):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.write("**First 10 Rows**")
                safe_dataframe(st.session_state.df.head(10), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.write("**Quick Actions**")
                csv = st.session_state.df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name="synthetic_dataset.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
                if st.button("🔍 Show Full Dataset", use_container_width=True):
                    st.markdown('<div class="info-card">', unsafe_allow_html=True)
                    safe_dataframe(st.session_state.df, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
        
        # Tabs for different sections
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 **Exploratory Analysis**", 
            "🔧 **Feature Engineering**", 
            "🤖 **Model Training**", 
            "🔮 **Predictions**", 
            "📈 **Evaluation**"
        ])
        
        # ====================================================================
        # TAB 1: EDA
        # ====================================================================
        with tab1:
            st.markdown('<p class="section-header">📊 Exploratory Data Analysis</p>', 
                       unsafe_allow_html=True)
            
            display_summary_statistics(st.session_state.df)
            st.markdown("---")
            
            display_correlation_matrix(st.session_state.df)
            st.markdown("---")
            
            display_distribution_plots(st.session_state.df)
            st.markdown("---")
            
            display_scatter_plots(st.session_state.df)
        
        # ====================================================================
        # TAB 2: FEATURE ENGINEERING
        # ====================================================================
        with tab2:
            st.markdown('<p class="section-header">🔧 Feature Engineering</p>', 
                       unsafe_allow_html=True)
            
            # Transformation preview
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
                st.metric("Categorical Encoding", "✅" if encode_categorical else "❌")
                st.markdown('</div>', unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
                st.metric("Scaling Method", scaling_method)
                st.markdown('</div>', unsafe_allow_html=True)
            with col3:
                st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
                st.metric("Original Features", st.session_state.df.shape[1])
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Apply and preview transformations
            if st.button("🔄 Apply Transformations & Preview", type="secondary"):
                df_processed = perform_feature_engineering(
                    st.session_state.df,
                    encode_categorical,
                    scaling_method
                )
                
                st.markdown("---")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    st.write("**Original Dataset**")
                    st.write(f"Shape: {st.session_state.df.shape}")
                    st.write("First 5 rows:")
                    safe_dataframe(st.session_state.df.head())
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    st.write("**Transformed Dataset**")
                    st.write(f"Shape: {df_processed.shape}")
                    st.write("First 5 rows:")
                    safe_dataframe(df_processed.head())
                    st.markdown('</div>', unsafe_allow_html=True)
            
            # Feature statistics
            st.markdown("---")
            st.markdown('<p class="subsection-header">📈 Feature Statistics</p>', unsafe_allow_html=True)
            
            numerical_cols = st.session_state.df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if col != 'Target':
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.markdown('<div class="info-card" style="text-align: center; padding: 0.5rem;">', unsafe_allow_html=True)
                        st.metric(f"{col} Mean", f"{st.session_state.df[col].mean():.2f}")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col2:
                        st.markdown('<div class="info-card" style="text-align: center; padding: 0.5rem;">', unsafe_allow_html=True)
                        st.metric(f"{col} Std", f"{st.session_state.df[col].std():.2f}")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col3:
                        st.markdown('<div class="info-card" style="text-align: center; padding: 0.5rem;">', unsafe_allow_html=True)
                        st.metric(f"{col} Min", f"{st.session_state.df[col].min():.2f}")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col4:
                        st.markdown('<div class="info-card" style="text-align: center; padding: 0.5rem;">', unsafe_allow_html=True)
                        st.metric(f"{col} Max", f"{st.session_state.df[col].max():.2f}")
                        st.markdown('</div>', unsafe_allow_html=True)
        
        # ====================================================================
        # TAB 3: MODEL
        # ====================================================================
        with tab3:
            st.markdown('<p class="section-header">🤖 Model Training & Analysis</p>', 
                       unsafe_allow_html=True)
            
            if st.session_state.model_trained:
                display_model_summary(
                    st.session_state.model,
                    st.session_state.model_type,
                    st.session_state.X_train
                )
                
                # Training info
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown('<div class="info-card">', unsafe_allow_html=True)
                    st.write("**Training Set**")
                    st.metric("Samples", len(st.session_state.X_train))
                    st.metric("Features", st.session_state.X_train.shape[1])
                    st.markdown('</div>', unsafe_allow_html=True)
                
                with col2:
                    st.markdown('<div class="info-card">', unsafe_allow_html=True)
                    st.write("**Test Set**")
                    st.metric("Samples", len(st.session_state.X_test))
                    st.metric("Holdout %", f"{test_size}%")
                    st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.info("👈 **Ready to Train!** Click 'Train Model' in the sidebar to build your first model.")
                st.markdown("""
                **What happens when you train:**
                1. Feature transformations are applied
                2. Data is split into training/test sets
                3. Selected model is trained
                4. Model parameters are optimized
                5. Ready for predictions & evaluation
                """)
                st.markdown('</div>', unsafe_allow_html=True)
        
        # ====================================================================
        # TAB 4: PREDICTIONS
        # ====================================================================
        with tab4:
            st.markdown('<p class="section-header">🔮 Predictions & Simulation</p>', 
                       unsafe_allow_html=True)
            
            if st.session_state.model_trained:
                display_predictions(
                    st.session_state.model,
                    st.session_state.X_test,
                    st.session_state.y_test,
                    st.session_state.problem_type
                )
            else:
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.info("🚀 **Train a model first!** Once trained, you'll see prediction visualizations and analysis here.")
                st.markdown('</div>', unsafe_allow_html=True)
        
        # ====================================================================
        # TAB 5: EVALUATION
        # ====================================================================
        with tab5:
            st.markdown('<p class="section-header">📈 Model Evaluation & Insights</p>', 
                       unsafe_allow_html=True)
            
            if st.session_state.model_trained:
                # Define known properties
                if st.session_state.problem_type == "Regression":
                    known_properties = f"""
                    **Known Relationships:**
                    - Target = 0.5 × Feature_1 + 0.3 × Feature_2 + 0.2 × Continuous_Var + noise
                    - Feature weights: 0.5 (strong), 0.3 (medium), 0.2 (weak)
                    - Noise level: {noise_level}
                    - Feature_3 is non-informative (by design)
                    """
                else:
                    known_properties = f"""
                    **Known Properties:**
                    - Binary classification (Class 0 vs Class 1)
                    - 2 informative features drive separation
                    - 1 redundant feature (correlated with informative)
                    - Noise level: {noise_level}% class overlap
                    - Random seed: 42 (reproducible)
                    """
                
                evaluate_model(
                    st.session_state.model,
                    st.session_state.X_test,
                    st.session_state.y_test,
                    st.session_state.problem_type,
                    known_properties
                )
                
                # Next steps
                st.markdown("---")
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.write("**🔄 Next Steps & Recommendations**")
                
                if st.session_state.problem_type == "Regression":
                    if hasattr(st.session_state, 'r2') and st.session_state.get('r2', 0) < 0.7:
                        st.write("""
                        **Suggestions to improve:**
                        1. Try Random Forest for non-linear relationships
                        2. Increase dataset size
                        3. Reduce noise level
                        4. Add interaction features
                        """)
                    else:
                        st.write("""
                        **Model is performing well! You could:**
                        1. Experiment with different models
                        2. Try more complex feature engineering
                        3. Adjust train/test split
                        4. Export model for production
                        """)
                else:
                    if hasattr(st.session_state, 'accuracy') and st.session_state.get('accuracy', 0) < 0.85:
                        st.write("""
                        **Suggestions to improve:**
                        1. Try different classification algorithms
                        2. Balance classes if imbalanced
                        3. Feature selection to remove noise
                        4. Hyperparameter tuning
                        """)
                    else:
                        st.write("""
                        **Great results! Consider:**
                        1. Testing on different synthetic datasets
                        2. Exploring feature importance
                        3. Trying ensemble methods
                        4. Cross-validation for robustness
                        """)
                st.markdown('</div>', unsafe_allow_html=True)
                
            else:
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.info("📊 **Model evaluation will appear here** after training. You'll see performance metrics, comparison with ground truth, and improvement suggestions.")
                st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        # Welcome screen with enhanced design
        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; color: white;">
            <h1 style="font-size: 2.5rem; margin-bottom: 1rem;">Welcome to SynthData AI! 🤖</h1>
            <p style="font-size: 1.2rem; margin-bottom: 2rem;">Your intelligent platform for synthetic data generation and machine learning modeling</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("")
        st.markdown('<p class="section-header">🚀 Getting Started</p>', unsafe_allow_html=True)
        
        # Feature cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="info-card">
                <h3>🎲 1. Generate Data</h3>
                <p>Create custom synthetic datasets with controlled properties for regression or classification problems.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="info-card">
                <h3>📊 2. Explore & Analyze</h3>
                <p>Visualize distributions, correlations, and relationships with interactive EDA tools.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="info-card">
                <h3>🤖 3. Train Models</h3>
                <p>Build and compare machine learning models with automatic feature engineering.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick start guide
        st.markdown("---")
        st.markdown('<p class="subsection-header">📋 Quick Start Guide</p>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-card">
        **Follow these steps:**
        
        1. **Configure** - Use the sidebar to set your problem type and dataset parameters
        2. **Generate** - Click "Generate Dataset" to create your synthetic data
        3. **Explore** - Navigate through the tabs to analyze your data
        4. **Transform** - Apply feature engineering in the Feature Engineering tab
        5. **Train** - Select a model and click "Train Model"
        6. **Evaluate** - Review predictions and performance metrics
        
        **Perfect for:** Students, researchers, and data scientists learning ML concepts!
        </div>
        """, unsafe_allow_html=True)
        
        # Stats preview
        st.markdown("---")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
            st.metric("Problem Types", "2")
            st.markdown('</div>', unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
            st.metric("Models Available", "4")
            st.markdown('</div>', unsafe_allow_html=True)
        with col3:
            st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
            st.metric("Visualizations", "10+")
            st.markdown('</div>', unsafe_allow_html=True)
        with col4:
            st.markdown('<div class="info-card" style="text-align: center; padding: 1rem;">', unsafe_allow_html=True)
            st.metric("Export Formats", "CSV")
            st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()