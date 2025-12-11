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

# Helper function to safely display DataFrames
def safe_dataframe(df, **kwargs):
    """
    Safely display DataFrame by ensuring proper data types for Arrow serialization
    """
    df_copy = df.copy()
    # Convert any object columns with numeric data to proper numeric types
    for col in df_copy.columns:
        if df_copy[col].dtype == 'object':
            try:
                df_copy[col] = pd.to_numeric(df_copy[col], errors='ignore')
            except:
                pass
    return st.dataframe(df_copy, **kwargs)

# Page configuration
st.set_page_config(
    page_title="Synthetic Data Modeling App",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 2rem;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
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
    st.subheader("📈 Summary Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Numerical Features**")
        safe_dataframe(df.describe(), width='stretch')
    
    with col2:
        st.write("**Dataset Info**")
        st.write(f"**Rows:** {df.shape[0]}")
        st.write(f"**Columns:** {df.shape[1]}")
        st.write(f"**Missing Values:** {df.isnull().sum().sum()}")
        st.write("**Data Types:**")
        st.write(df.dtypes)

def display_correlation_matrix(df):
    """Display correlation matrix"""
    st.subheader("🔗 Correlation Matrix")
    
    # Select only numerical columns
    numerical_df = df.select_dtypes(include=[np.number])
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', 
                center=0, fmt='.2f', ax=ax)
    st.pyplot(fig)
    plt.close()

def display_distribution_plots(df):
    """Display distribution plots for all numerical features"""
    st.subheader("📊 Distribution Plots")
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    # Create subplots
    n_cols = 3
    n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
    
    for idx, col in enumerate(numerical_cols):
        if idx < len(axes):
            axes[idx].hist(df[col], bins=30, edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {col}')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
    
    # Hide empty subplots
    for idx in range(len(numerical_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

def display_scatter_plots(df):
    """Display scatter plots of features vs target"""
    st.subheader("🎯 Features vs Target")
    
    numerical_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
                      if col != 'Target']
    
    # Create interactive scatter plots using plotly
    for col in numerical_cols:
        fig = px.scatter(df, x=col, y='Target', 
                        title=f'{col} vs Target',
                        trendline="ols",
                        labels={col: col, 'Target': 'Target'})
        st.plotly_chart(fig, width='stretch')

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
        st.success("✅ Categorical variables encoded")
    
    # Scaling
    if scaling_method != "None":
        numerical_cols = [col for col in df_processed.select_dtypes(
            include=[np.number]).columns if col != 'Target']
        
        if scaling_method == "StandardScaler":
            scaler = StandardScaler()
        else:  # MinMaxScaler
            scaler = MinMaxScaler()
        
        df_processed[numerical_cols] = scaler.fit_transform(
            df_processed[numerical_cols]
        )
        st.success(f"✅ Features scaled using {scaling_method}")
    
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
    st.subheader("📋 Model Summary")
    
    if model_type == "Linear Regression":
        st.write(f"**Model Type:** {model_type}")
        st.write(f"**Intercept:** {model.intercept_:.4f}")
        st.write("**Coefficients:**")
        coef_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Coefficient': model.coef_
        })
        safe_dataframe(coef_df, width='stretch')
    
    elif model_type == "Logistic Regression":
        st.write(f"**Model Type:** {model_type}")
        st.write(f"**Intercept:** {model.intercept_[0]:.4f}")
        st.write("**Coefficients:**")
        coef_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Coefficient': model.coef_[0]
        })
        safe_dataframe(coef_df, width='stretch')
    
    else:  # Random Forest
        st.write(f"**Model Type:** {model_type}")
        st.write(f"**Number of Estimators:** {model.n_estimators}")
        st.write("**Feature Importances:**")
        importance_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        safe_dataframe(importance_df, width='stretch')
        
        # Plot feature importances
        fig = px.bar(importance_df, x='Importance', y='Feature', 
                     orientation='h', title='Feature Importances')
        st.plotly_chart(fig, width='stretch')

# ============================================================================
# SIMULATION & PREDICTION
# ============================================================================

def display_predictions(model, X_test, y_test, problem_type):
    """
    Display predictions vs actual values
    """
    st.subheader("🔮 Predictions vs Actual Values")
    
    y_pred = model.predict(X_test)
    
    if problem_type == "Regression":
        # Create prediction comparison DataFrame
        results_df = pd.DataFrame({
            'Actual': y_test,
            'Predicted': y_pred,
            'Residual': y_test - y_pred
        })
        
        st.write("**Sample Predictions:**")
        safe_dataframe(results_df.head(20), width='stretch')
        
        # Scatter plot: Predicted vs Actual
        fig1 = px.scatter(results_df, x='Actual', y='Predicted',
                         title='Predicted vs Actual Values',
                         labels={'Actual': 'Actual Values', 
                                'Predicted': 'Predicted Values'})
        fig1.add_trace(go.Scatter(x=[results_df['Actual'].min(), 
                                     results_df['Actual'].max()],
                                 y=[results_df['Actual'].min(), 
                                    results_df['Actual'].max()],
                                 mode='lines', name='Perfect Prediction',
                                 line=dict(color='red', dash='dash')))
        st.plotly_chart(fig1, width='stretch')
        
        # Residual plot
        fig2 = px.scatter(results_df, x='Predicted', y='Residual',
                         title='Residual Plot',
                         labels={'Predicted': 'Predicted Values', 
                                'Residual': 'Residuals'})
        fig2.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(fig2, width='stretch')
        
        # Residual distribution
        fig3, ax = plt.subplots(figsize=(10, 6))
        ax.hist(results_df['Residual'], bins=30, edgecolor='black', alpha=0.7)
        ax.set_title('Residual Distribution')
        ax.set_xlabel('Residual')
        ax.set_ylabel('Frequency')
        st.pyplot(fig3)
        plt.close()
        
    else:  # Classification
        # Prediction probabilities (if available)
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)
            results_df = pd.DataFrame({
                'Actual': y_test,
                'Predicted': y_pred,
                'Probability_Class_0': y_pred_proba[:, 0],
                'Probability_Class_1': y_pred_proba[:, 1]
            })
        else:
            results_df = pd.DataFrame({
                'Actual': y_test,
                'Predicted': y_pred
            })
        
        st.write("**Sample Predictions:**")
        safe_dataframe(results_df.head(20), width='stretch')
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title('Confusion Matrix')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
        plt.close()

# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test, problem_type, known_properties):
    """
    Evaluate model performance and compare with known properties
    """
    st.subheader("📊 Model Evaluation")
    
    y_pred = model.predict(X_test)
    
    if problem_type == "Regression":
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("RMSE", f"{rmse:.4f}")
        with col2:
            st.metric("MAE", f"{mae:.4f}")
        with col3:
            st.metric("R² Score", f"{r2:.4f}")
        
        # Interpretation
        st.write("---")
        st.write("**📝 Model Performance Analysis:**")
        
        if r2 > 0.8:
            st.success(f"✅ **Excellent fit!** The model explains {r2*100:.2f}% of the variance in the target variable.")
        elif r2 > 0.6:
            st.info(f"ℹ️ **Good fit.** The model explains {r2*100:.2f}% of the variance in the target variable.")
        else:
            st.warning(f"⚠️ **Moderate fit.** The model explains {r2*100:.2f}% of the variance. Consider more features or a different model.")
        
        st.write(f"**Average prediction error (MAE):** {mae:.4f}")
        st.write(f"**Root mean squared error (RMSE):** {rmse:.4f}")
        
        # Compare with known properties
        st.write("---")
        st.write("**🎯 Comparison with Known Dataset Properties:**")
        st.write(known_properties)
        
        if r2 > 0.7:
            st.success("✅ The model successfully captured the relationships embedded in the synthetic data!")
        else:
            st.warning("⚠️ The model partially captured the relationships. Try adjusting features or model parameters.")
    
    else:  # Classification
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Accuracy", f"{accuracy:.4f}")
        with col2:
            st.metric("Precision", f"{precision:.4f}")
        with col3:
            st.metric("Recall", f"{recall:.4f}")
        
        # Classification report
        st.write("---")
        st.write("**Classification Report:**")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        safe_dataframe(report_df, width='stretch')
        
        # Interpretation
        st.write("---")
        st.write("**📝 Model Performance Analysis:**")
        
        if accuracy > 0.9:
            st.success(f"✅ **Excellent classification!** Accuracy: {accuracy*100:.2f}%")
        elif accuracy > 0.75:
            st.info(f"ℹ️ **Good classification.** Accuracy: {accuracy*100:.2f}%")
        else:
            st.warning(f"⚠️ **Moderate classification.** Accuracy: {accuracy*100:.2f}%. Consider tuning the model.")
        
        # Compare with known properties
        st.write("---")
        st.write("**🎯 Comparison with Known Dataset Properties:**")
        st.write(known_properties)
        
        if accuracy > 0.8:
            st.success("✅ The model successfully captured the classification patterns in the synthetic data!")
        else:
            st.warning("⚠️ The model partially captured the patterns. Try adjusting features or model parameters.")

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown('<p class="main-header">📊 Synthetic Data Modeling & Simulation</p>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar controls
    st.sidebar.title("⚙️ Control Panel")
    st.sidebar.markdown("---")
    
    # ========================================================================
    # 1. DATA GENERATION SECTION
    # ========================================================================
    st.sidebar.header("1️⃣ Data Generation")
    
    problem_type = st.sidebar.selectbox(
        "Problem Type",
        ["Regression", "Classification"]
    )
    
    n_samples = st.sidebar.slider(
        "Number of Samples",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100
    )
    
    mean = st.sidebar.slider(
        "Mean (Continuous Variable)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
        step=5.0
    )
    
    std_dev = st.sidebar.slider(
        "Standard Deviation",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        step=1.0
    )
    
    noise_level = st.sidebar.slider(
        "Noise Level",
        min_value=0.0,
        max_value=50.0,
        value=10.0,
        step=1.0
    )
    
    if st.sidebar.button("🎲 Generate Dataset", type="primary"):
        with st.spinner("Generating synthetic dataset..."):
            st.session_state.df = generate_synthetic_data(
                n_samples, mean, std_dev, noise_level, problem_type
            )
            st.session_state.data_generated = True
            st.session_state.model_trained = False
            st.sidebar.success("✅ Dataset generated!")
    
    st.sidebar.markdown("---")
    
    # ========================================================================
    # 2. FEATURE ENGINEERING SECTION
    # ========================================================================
    st.sidebar.header("2️⃣ Feature Engineering")
    
    encode_categorical = st.sidebar.checkbox(
        "Encode Categorical Variables",
        value=True
    )
    
    scaling_method = st.sidebar.selectbox(
        "Scaling Method",
        ["None", "StandardScaler", "MinMaxScaler"]
    )
    
    st.sidebar.markdown("---")
    
    # ========================================================================
    # 3. MODELING SECTION
    # ========================================================================
    st.sidebar.header("3️⃣ Modeling")
    
    if problem_type == "Regression":
        model_type = st.sidebar.selectbox(
            "Model Type",
            ["Linear Regression", "Random Forest Regressor"]
        )
    else:
        model_type = st.sidebar.selectbox(
            "Model Type",
            ["Logistic Regression", "Random Forest Classifier"]
        )
    
    test_size = st.sidebar.slider(
        "Test Size (%)",
        min_value=10,
        max_value=50,
        value=20,
        step=5
    ) / 100
    
    if st.sidebar.button("🚀 Train Model", type="primary"):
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
                    df_processed, model_type, problem_type, test_size
                )
                
                # Store in session state
                st.session_state.model = model
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.model_trained = True
                st.session_state.model_type = model_type
                st.session_state.problem_type = problem_type
                
                st.sidebar.success("✅ Model trained!")
        else:
            st.sidebar.error("⚠️ Please generate data first!")
    
    # ========================================================================
    # MAIN CONTENT AREA
    # ========================================================================
    
    if st.session_state.data_generated:
        # Display raw data
        with st.expander("🔍 View Raw Dataset", expanded=False):
            safe_dataframe(st.session_state.df, width='stretch')
            
            # Download button
            csv = st.session_state.df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="synthetic_data.csv",
                mime="text/csv"
            )
        
        # Tabs for different sections
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 EDA", 
            "🔧 Feature Engineering", 
            "🤖 Model", 
            "🔮 Predictions", 
            "📈 Evaluation"
        ])
        
        # ====================================================================
        # TAB 1: EDA
        # ====================================================================
        with tab1:
            st.markdown('<p class="section-header">Exploratory Data Analysis</p>', 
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
            st.markdown('<p class="section-header">Feature Engineering</p>', 
                       unsafe_allow_html=True)
            
            st.write("**Selected Transformations:**")
            st.write(f"- Encode Categorical Variables: **{encode_categorical}**")
            st.write(f"- Scaling Method: **{scaling_method}**")
            
            if st.button("Apply Transformations"):
                df_processed = perform_feature_engineering(
                    st.session_state.df,
                    encode_categorical,
                    scaling_method
                )
                
                st.write("**Transformed Dataset:**")
                safe_dataframe(df_processed, width='stretch')
                
                st.write("**Comparison:**")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Original Dataset (first 5 rows)**")
                    safe_dataframe(st.session_state.df.head())
                
                with col2:
                    st.write("**Transformed Dataset (first 5 rows)**")
                    safe_dataframe(df_processed.head())
        
        # ====================================================================
        # TAB 3: MODEL
        # ====================================================================
        with tab3:
            st.markdown('<p class="section-header">Model Training & Summary</p>', 
                       unsafe_allow_html=True)
            
            if st.session_state.model_trained:
                display_model_summary(
                    st.session_state.model,
                    st.session_state.model_type,
                    st.session_state.X_train
                )
                
                st.write("---")
                st.write("**Training Set Size:**", len(st.session_state.X_train))
                st.write("**Test Set Size:**", len(st.session_state.X_test))
            else:
                st.info("👈 Train a model using the sidebar controls to see results here.")
        
        # ====================================================================
        # TAB 4: PREDICTIONS
        # ====================================================================
        with tab4:
            st.markdown('<p class="section-header">Predictions & Simulation</p>', 
                       unsafe_allow_html=True)
            
            if st.session_state.model_trained:
                display_predictions(
                    st.session_state.model,
                    st.session_state.X_test,
                    st.session_state.y_test,
                    st.session_state.problem_type
                )
            else:
                st.info("👈 Train a model using the sidebar controls to see predictions here.")
        
        # ====================================================================
        # TAB 5: EVALUATION
        # ====================================================================
        with tab5:
            st.markdown('<p class="section-header">Model Evaluation</p>', 
                       unsafe_allow_html=True)
            
            if st.session_state.model_trained:
                # Define known properties
                if st.session_state.problem_type == "Regression":
                    known_properties = """
                    **Known Relationships in Synthetic Data:**
                    - Target = 0.5 × Feature_1 + 0.3 × Feature_2 + 0.2 × Continuous_Var + noise
                    - Feature_1 has the strongest influence (coefficient: 0.5)
                    - Feature_2 has moderate influence (coefficient: 0.3)
                    - Continuous_Var has weaker influence (coefficient: 0.2)
                    - Feature_3 is less informative (by design)
                    """
                else:
                    known_properties = """
                    **Known Properties of Synthetic Data:**
                    - Binary classification problem (Class 0 vs Class 1)
                    - 2 informative features that determine class separation
                    - 1 redundant feature
                    - Noise level affects class overlap
                    """
                
                evaluate_model(
                    st.session_state.model,
                    st.session_state.X_test,
                    st.session_state.y_test,
                    st.session_state.problem_type,
                    known_properties
                )
            else:
                st.info("👈 Train a model using the sidebar controls to see evaluation here.")
    
    else:
        # Welcome screen
        st.info("👈 **Get Started:** Use the sidebar to generate a synthetic dataset!")
        
        st.write("""
        ## 🎯 About This App
        
        This comprehensive application guides you through the complete data science workflow:
        
        ### 1️⃣ **Synthetic Data Generation**
        - Create datasets with known properties
        - Control sample size, distribution parameters, and noise levels
        - Choose between regression and classification problems
        
        ### 2️⃣ **Exploratory Data Analysis (EDA)**
        - Automatic summary statistics
        - Correlation matrices
        - Distribution plots
        - Scatter plots showing relationships
        
        ### 3️⃣ **Feature Engineering**
        - Encode categorical variables
        - Apply scaling transformations
        - Compare original vs transformed data
        
        ### 4️⃣ **Model Training**
        - Linear/Logistic Regression
        - Random Forest models
        - View model parameters and feature importances
        
        ### 5️⃣ **Predictions & Simulation**
        - Visualize predicted vs actual values
        - Analyze residuals
        - View confusion matrices (classification)
        
        ### 6️⃣ **Model Evaluation**
        - Comprehensive performance metrics
        - Compare model behavior to known data properties
        - Validate if the model captured true relationships
        
        ---
        
        **📚 Perfect for:** Students learning data science, modeling, and simulation concepts!
        """)

if __name__ == "__main__":
    main()
