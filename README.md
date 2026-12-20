# 🚗 Car Price Prediction using Machine Learning

## Project Overview
This project predicts the selling price of used cars using Machine Learning. It uses car-related features such as manufacturing year, present price, kilometers driven, fuel type, transmission, and previous owners.

The project was developed as **Project 3 of the CodeAlpha Data Science Internship**.

## Objectives
- Analyze used-car data.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Build and evaluate regression models.
- Predict used-car selling prices.
- Develop an interactive web application using Streamlit.

## Dataset
The dataset contains the following features:

- Car_Name
- Year
- Selling_Price
- Present_Price
- Driven_kms
- Fuel_Type
- Selling_type
- Transmission
- Owner

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Google Colab
- Git and GitHub

## Machine Learning Models
Two regression algorithms were trained and evaluated:

1. Linear Regression
2. Random Forest Regression

**Selected Model:** Linear Regression

The selected model's intercept, coefficients, and feature names are exported to JSON for deployment.

## Web Application
An interactive Streamlit application allows users to enter:
- Manufacturing year
- Present price
- Kilometers driven
- Previous owners
- Fuel type
- Seller type
- Transmission type

The application displays the estimated selling price in lakhs.

## Project Structure

```text
CodeAlpha_Car_Price_Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── images/
├── models/
│   ├── car_price_model.json
│   └── car_price_model_bundle.pkl
│
├── notebooks/
│   └── Car_Price_Prediction.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/vanshika-2105/CodeAlpha_Car_Price_Prediction.git
```

### 2. Open the project folder

```bash
cd CodeAlpha_Car_Price_Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app/app.py
```

## Model Deployment
The trained Linear Regression model is exported as a JSON file containing its coefficients, intercept, and feature names.

The Streamlit application uses NumPy to calculate predictions without loading the scikit-learn model object locally.

## Internship
**Organization:** CodeAlpha  
**Domain:** Data Science  
**Project:** Car Price Prediction

## Author
**Vanshika Prajapati**

GitHub: https://github.com/vanshika-2105
