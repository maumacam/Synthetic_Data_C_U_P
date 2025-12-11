# Synthetic Data Modeling & Simulation App

A comprehensive Streamlit application for generating synthetic datasets, performing exploratory data analysis, feature engineering, modeling, and evaluation.

## 🎯 Features

### 1. Synthetic Dataset Generation
- Generate regression or classification datasets with known properties
- Adjustable parameters:
  - Sample size (100-5000)
  - Mean and standard deviation for continuous variables
  - Noise level
- Includes continuous, categorical, and target variables

### 2. Exploratory Data Analysis (EDA)
- **Summary Statistics**: Comprehensive statistical overview
- **Correlation Matrix**: Heatmap showing feature relationships
- **Distribution Plots**: Histograms for all numerical features
- **Scatter Plots**: Interactive plots showing features vs target with trendlines

### 3. Feature Engineering
- **Categorical Encoding**: Label encoding for categorical variables
- **Scaling Options**:
  - StandardScaler (z-score normalization)
  - MinMaxScaler (0-1 range)
  - No scaling
- Side-by-side comparison of original vs transformed data

### 4. Modeling
- **Regression Models**:
  - Linear Regression
  - Random Forest Regressor
- **Classification Models**:
  - Logistic Regression
  - Random Forest Classifier
- Model summaries including coefficients and feature importances
- Adjustable train-test split ratio

### 5. Simulation & Prediction
- **Regression**:
  - Predicted vs Actual scatter plots
  - Residual plots
  - Residual distribution histograms
- **Classification**:
  - Confusion matrix
  - Prediction probabilities
  - Sample predictions display

### 6. Model Evaluation
- **Regression Metrics**: RMSE, MAE, R² Score
- **Classification Metrics**: Accuracy, Precision, Recall
- **Comparison with Known Properties**: Validates if the model successfully captured the embedded relationships
- Detailed performance analysis and recommendations

## 🚀 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Synthetic_Data_C_U_P
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📦 Dependencies

- streamlit==1.31.0
- numpy==1.24.3
- pandas==2.0.3
- matplotlib==3.7.2
- seaborn==0.12.2
- plotly==5.16.1
- scikit-learn==1.3.0

## 🎮 Usage

1. Run the Streamlit app:
```bash
streamlit run app.py
```

2. Open your browser to the provided URL (typically `http://localhost:8501`)

3. Follow the workflow:
   - **Step 1**: Configure data generation parameters in the sidebar
   - **Step 2**: Click "Generate Dataset" to create synthetic data
   - **Step 3**: Explore the data in the EDA tab
   - **Step 4**: Configure feature engineering options
   - **Step 5**: Select a model and click "Train Model"
   - **Step 6**: View predictions and evaluation metrics

## 📊 App Workflow

```
Data Generation → EDA → Feature Engineering → Model Training → Predictions → Evaluation
```

### Sidebar Controls
- **Data Generation**: Problem type, sample size, distribution parameters, noise level
- **Feature Engineering**: Categorical encoding, scaling method
- **Modeling**: Model selection, train-test split ratio

### Main Tabs
1. **📊 EDA**: Summary statistics, correlations, distributions, scatter plots
2. **🔧 Feature Engineering**: Apply and compare transformations
3. **🤖 Model**: View model summary and parameters
4. **🔮 Predictions**: Visualize predictions vs actual values
5. **📈 Evaluation**: Performance metrics and comparison with known properties

## 🎓 Educational Purpose

This app is designed for students and learners to:
- Understand synthetic data generation
- Practice exploratory data analysis
- Learn feature engineering techniques
- Compare different modeling approaches
- Evaluate model performance objectively
- Validate that models can recover known relationships

## 🎨 UI Features

- Clean, responsive layout
- Interactive Plotly visualizations
- Organized tabs for different workflow stages
- Expandable sections for detailed views
- Download capability for generated datasets
- Real-time feedback and success messages

## 📝 Known Data Properties

### Regression
```
Target = 0.5 × Feature_1 + 0.3 × Feature_2 + 0.2 × Continuous_Var + noise
```

### Classification
- Binary classification (Class 0 vs Class 1)
- 2 informative features
- 1 redundant feature
- Controllable noise level

## 🔍 Example Use Cases

1. **Learning Linear Regression**: Generate regression data, train a linear model, and see if the coefficients match the known relationships

2. **Understanding Noise Impact**: Adjust noise levels and observe how it affects model performance

3. **Comparing Models**: Train both Linear Regression and Random Forest on the same data to compare performance

4. **Feature Importance**: Use Random Forest to understand which features are most important

5. **Classification Performance**: Generate classification data and evaluate different metrics

## 🛠️ Customization

You can extend the app by:
- Adding more model types (SVM, Neural Networks, etc.)
- Implementing time series generation and ARIMA models
- Adding cross-validation
- Including hyperparameter tuning
- Adding more feature engineering options

## 📄 License

This project is open-source and available for educational purposes.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 💡 Tips for Best Results

1. Start with low noise levels to see clear patterns
2. Use larger sample sizes (1000+) for more stable results
3. Try both scaling methods to understand their impact
4. Compare Linear vs Random Forest models on the same data
5. Adjust the train-test split to see how it affects evaluation metrics

## 📧 Support

For questions or issues, please open an issue in the repository.

---

**Happy Modeling! 📊🚀**
