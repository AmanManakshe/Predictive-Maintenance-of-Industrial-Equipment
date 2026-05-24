# Machine Failure Multiclassification & Predictive Maintenance

This repository contains a comprehensive data science and machine learning workflow for predicting and classifying machine failures. By leveraging operating parameters such as temperature, torque, rotational speed, and tool wear, the project aims to minimize unplanned downtime through predictive maintenance.

## 📋 Project Overview

Unplanned machine failures can lead to significant financial losses and operational delays in industrial settings. This project treats predictive maintenance as a **Multiclass Classification** problem. Instead of just predicting whether a machine will fail or not, it focuses on classifying the specific *type* of failure, enabling specialized maintenance actions.

## 📊 Dataset Structure

The notebook processes a predictive maintenance dataset containing **10,000 entries** with the following key attributes:

* **UDI**: Unique identifier for each record.
* **Product ID**: Specific serial/variant ID.
* **Type**: Quality variant of the machine (e.g., L for low, M for medium, H for high quality).
* **Air temperature [K]**: External ambient environment temperature.
* **Process temperature [K]**: Internal operational temperature.
* **Rotational speed [rpm]**: The rotation rate of the tool.
* **Torque [Nm]**: Rotational force applied.
* **Tool wear [min]**: Duration the tool has been in active use.
* **Target**: Binary indicator (0 = No Failure, 1 = Failure).
* **Failure Type**: The classification target mapping out specific machine anomalies (e.g., *No Failure, Tool Wear Failure, Heat Dissipation Failure, Power Failure, Overstrain Failure, Random Failures*).

## ⚙️ Core Workflow

The Jupyter Notebook guides you through the complete end-to-end Machine Learning pipeline:

1. **Environment Setup**: Integrated Google Colab drive mounting and library configurations.
2. **Exploratory Data Analysis (EDA)**: Checking for missing values, studying statistical summaries, and mapping the distributions of failures.
3. **Data Preprocessing**: Handling categorical encodings, splitting data into stratified training/testing sets, and feature scaling (`StandardScaler`).
4. **Model Training**: Implementing robust classification algorithms (such as `RandomForestClassifier`) optimized for handling class imbalances.
5. **Model Evaluation**: Evaluating capabilities using classification metrics (Precision, Recall, F1-Score, and Confusion Matrix).
6. **Explainable AI (XAI)**: Utilizing `SHAP` (SHapley Additive exPlanations) values to build summary plots, explaining exactly how individual features (like torque or speed) contribute to a specific failure forecast.

## 🛠️ Requirements & Installation

To run this notebook locally or in an online environment (like Google Colab/Kaggle), make sure you have the following prerequisites installed:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn shap

```

### Libraries Used:

* **Data Manipulation**: `pandas`, `numpy`
* **Visualization**: `matplotlib`, `seaborn`
* **Machine Learning**: `scikit-learn`
* **Model Interpretability**: `shap`

## 🚀 How to Run

1. Clone this repository to your local machine or download the `.ipynb` file directly.
2. Ensure you have your dataset (`predictive_maintenance.csv`) in your local workspace or Google Drive path.
3. Launch Jupyter Notebook or JupyterLab:
```bash
jupyter notebook predictive_maintenance.ipynb

```


4. If running on **Google Colab**, update the CSV path line to match your Drive directory setup:
```python
df = pd.read_csv('/path_to_your_folder/predictive_maintenance.csv')

```


5. Execute the cells sequentially to see the model train, evaluate, and output feature importance profiles.

## 📈 Future Improvements

* Experimentation with advanced gradient boosting frameworks (`XGBoost`, `LightGBM`, or `CatBoost`) to boost minor class recall metrics.
* Implementation of advanced balancing techniques (like `SMOTE`) to mitigate heavily skewed machine failure categories.