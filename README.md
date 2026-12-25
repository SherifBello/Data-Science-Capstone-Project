# DATA SCIENCE CAPSTONE PROJECT
A Data Science Capstone Project (Exploratory Analysis and Prediction of Cooking Gas Prices in Gombe State) under the Future Tech Fellowship (FutureMap Foundation) program.
## EXPLORATORY ANALYSIS AND PREDICTION OF COOKING GAS PRICES IN GOMBE STATE

**A Data Science Project Report**
  
**Project Type:** Supervised Machine Learning – Regression  
**Primary Algorithm:** Polynomial Linear Regression & Random Forest Regressor
**Programming Language:** Python  
**Libraries:** Pandas, NumPy, Matplotlib, Scikit-learn  
**Target Variable:** LPG Retail Selling Price (NGN/kg)

---

## 1. Overview

This project focuses on developing a machine-learning model to predict the retail selling price of Liquefied Petroleum Gas (LPG) in the Nigerian market especially Gombe State.

The project uses historical LPG sales records combined with historical USD/NGN exchange-rate and propane-price information to investigate the relationship between economic factors, historical sales patterns and LPG retail prices.

Python is used for data cleaning, data integration, exploratory data analysis, feature engineering, model development and evaluation.

Regression Model was selected as the primary machine-learning algorithm because it provides an interpretable approach to understanding relationships between independent variables and LPG selling prices.

Two modelling approaches are being investigated:

- **Model A:** Random Forest Regressor was used to predict the total sales amount per transaction.
- **Model B:** Polynomial Linear Regression using USD/NGN exchange rate, propane price, month, day of the week and year to predict the selling price per kg.

The experiment with Model A produced Total Amount MAE of ₦137.55, an RMSE of ₦2,937.96 and an R² score of 0.971.

Model B also produced an MAE of ₦55.8/kg, an RMSE of ₦73.54/kg and an R² score of 0.723.

The model that predicts the selling price was deployed using the ONNX runtime web for easier interaction and usage.

## 2. Introduction

Liquefied Petroleum Gas is an important source of energy for households, businesses and industries in Nigeria.

However, LPG retail prices are influenced by several economic and operational factors, including:

- Foreign exchange fluctuations.
- International LPG market prices.
- Domestic supply and demand.
- Depot and wholesale prices.
- Transportation and distribution expenses.
- Importation costs.
- Government policies and market regulations.

Fluctuations in these factors can make LPG pricing difficult to predict.

Machine learning provides an opportunity to analyse historical data, identify patterns and develop predictive models that can support pricing decisions.

This project focuses on developing a machine-learning-based application capable of predicting the retail selling price of LPG per kilogram (₦/kg).

The application uses historical LPG price information, the USD/NGN exchange rate and propane prices to identify relationships between economic and calendar-related variables and LPG selling prices.

A Polynomial Linear Regression model was developed using Python and Scikit-learn. After training and validation, the model was converted into the ONNX format and integrated into a browser-based application using JavaScript and ONNX Runtime Web.

The resulting application allows users to provide relevant input variables and obtain an estimated LPG selling price without having to execute Python code.

This project applies data science techniques to historical Gombe LPG sales data to investigate the feasibility of predicting retail LPG prices.

## 3. Problem Statement

LPG retail prices in Nigeria experience fluctuations influenced by economic conditions and supply-chain factors.

Businesses involved in LPG distribution and retail operations need reliable information to understand price movements and support purchasing, inventory and pricing decisions.

Traditional approaches that rely entirely on historical observations and manual market monitoring may not adequately capture relationships between multiple variables.

Therefore, this project investigates how machine learning, particularly Linear Regression and Random Forest Regressor, can be used to predict LPG retail selling prices using historical sales information, exchange-rate data and propane prices.

## 4. Project Aim and Objectives

### 4.1 Aim

To develop a machine-learning model capable of predicting Gombe LPG retail selling prices using historical sales, foreign exchange and propane-price data.

### 4.2 Objectives

1. Collect and examine historical LPG sales records.
2. Obtain historical USD/NGN exchange-rate and propane-price data.
3. Clean and preprocess the datasets.
4. Integrate the datasets using their date columns.
5. Aggregate transaction-level records into daily observations.
6. Calculate daily weighted average LPG selling prices.
7. Perform exploratory data analysis.
8. Apply feature engineering to identify useful predictive variables.
9. Develop a regression-based machine-learning model for predicting LPG prices.
10. Evaluate model performance using MAE, RMSE and R².
11. Investigate the relationship between USD/NGN exchange rates, propane prices and LPG prices.
12. Evaluate the predictive performance of the trained model.
13. Convert the trained model into ONNX format for deployment.
14. Develop a JavaScript-based web application for model inference.
15. Provide an easy-to-use interface for obtaining LPG price predictions.

## 5. Dataset Description

Two primary datasets were used.

### 5.1 LPG Sales Dataset

The original LPG sales dataset was sourced from Salida Gasplant in Gombe. The previous README described the compilation of 379 PDF files. The updated notebook loads the consolidated CSV file, which contains 23,453 records and 11 columns.

It contains historical sales information, including transaction dates, quantities sold, transaction amounts and other operational details.

### 5.2 USD/NGN Exchange-Rate and Propane-Price Dataset

The historical exchange-rate data was sourced from FXConverter.tech, as documented in the original README. The updated notebook uses a combined exchange-rate and propane-price dataset containing 553 observations and three columns:

- Date
- Propane (USD/Gal)
- USD_NGN

The exchange-rate variable was introduced to investigate whether fluctuations in the Nigerian naira against the US dollar contribute to changes in domestic LPG retail prices. Historical propane prices provide an additional indicator of international market conditions. The original propane data provider is not identified in the uploaded notebook and should be documented when confirmed.

### 5.3 Dataset Integration

The datasets were integrated using the Pandas `merge()` function.

The Date column was used as the common key.

A left join was selected to preserve all LPG sales transactions, including dates without a corresponding exchange-rate record.

Missing values were subsequently handled using the `dropna()` function. The merge validates a many-to-one relationship between sales transactions and market data.

## 6. Data Preprocessing and Aggregation

The original LPG dataset contained multiple transactions recorded on the same date.

Since the prediction objective focuses on daily LPG selling prices, transaction-level data was aggregated into daily observations.

Transactions with zero or invalid total kilograms were removed. Propane prices were converted from USD/gallon to NGN/kg using the notebook’s assumed conversion factor of 1.866 kg/gallon:

**Propane_NGN = (Propane USD/gallon ÷ 1.866) × USD_NGN**

The weighted average selling price was calculated using:

**Daily LPG Price = Total Daily Revenue / Total Daily Quantity Sold**

Mathematically:

$$
P_t=\frac{\sum Revenue_t}{\sum Quantity_t}
$$

Where:

- $P_t$ represents the daily weighted average LPG price.
- Revenue represents the total daily sales revenue.
- Quantity represents the total kilograms of LPG sold.

This method accounts for differences in the quantities purchased by customers.

### 6.1 Aggregated Dataset

The resulting daily dataset contains:

| Variable | Description |
|---|---|
| Date | Transaction date |
| Total_kg | Total kilograms sold |
| Total_Revenue | Total sales revenue in NGN |
| Transaction_count | Number of transactions |
| USD_NGN | Exchange rate |
| Propane_NGN | Propane price in NGN/kg |
| Price/Kg | Weighted average selling price in NGN/kg |

The updated notebook displays an aggregated dataset containing 317 observations and seven columns before calendar features are added.

The source date format requires verification: the notebook parses mixed-format dates with dayfirst=False, while some market-data dates appear to use day/month/year. This may cause incorrect date alignment.

These represent dates with recorded sales, not necessarily consecutive calendar days.

## 7. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was used to understand the structure, distribution and behaviour of the dataset.

The main areas of investigation include:

1. LPG retail price movements over time.
2. Changes in USD/NGN exchange rates.
3. Daily sales quantities.
4. Daily revenue patterns.
5. Relationships between exchange rates, propane prices and LPG prices.

Matplotlib was used to visualise the historical LPG price trend.

The purpose of EDA is to identify patterns and relationships that may help inform the selection of machine-learning features.

### 7.1 Daily Average LPG Price in Gombe

<img width="1389" height="590" alt="daily_lpg_price" src="https://github.com/user-attachments/assets/52e1faa7-a187-4626-b335-c66034aad68b" />


*Figure 1: Daily average LPG price trend from the updated notebook. The plotted dates are subject to the date-format limitation described in Section 6.1.*

### 7.2 Relationship Between Exchange Rate and LPG Price

<img width="865" height="545" alt="exchange_rate_lpg_price" src="https://github.com/user-attachments/assets/dfa3fc11-77e2-4495-aceb-ccc8146af91f" />


*Figure 2: Observed LPG prices and the fitted linear trend from the notebook. Association does not establish causation.*

The notebook also reports a Pearson correlation coefficient of 0.5608 between propane price in NGN/kg and LPG price per kilogram, indicating a moderate positive association in the processed dataset.

## 8. Feature Engineering

Feature engineering involves creating meaningful input variables from existing data to improve machine-learning performance.

Two approaches were considered.

### 8.1 Model A: Random Forest Regressor

This model uses the following features to train the data;

numerical features = Quantity, Measure Unit (Kg), Unit Price (NGN), Month, Day of Week, Day.

Categorical features = Description of Item.

The target is the Total Amount (NGN) for each sales transaction.

### 8.2 Model B: Linear Regression

Model B uses economic and calendar variables without previous LPG prices.

The independent variables are:

| Feature | Description |
|---|---|
| USD_NGN | Exchange rate |
| Propane_NGN | Propane price in NGN/kg |
| Month | Month of the year |
| Day_of_Week | Day of the week (Monday = 0, Sunday = 6) |
| Year | Calendar year |

The dependent variable is:

**Price/Kg**

This approach investigates whether exchange rates, propane prices and calendar patterns can explain variations in LPG retail prices without relying on previous selling prices.


## 9. Machine Learning Model Development

### 9.1 Model Selection

The project adopted a Linear Regression algorithm enhanced with Polynomial Features of degree 2.

Polynomial Linear Regression was selected to allow the model to capture nonlinear relationships between the input variables and LPG prices.

### 9.2 Polynomial Feature Engineering

Ordinary Linear Regression assumes a linear relationship between input variables and the target.

However, the relationship between exchange rates and LPG prices may not always be strictly linear.

PolynomialFeatures(2) expands the original input variables by generating additional mathematical combinations, including squared terms and interaction terms.

For five input variables, PolynomialFeatures(2) creates 21 terms including the constant, five original terms, five squared terms and ten pairwise interaction terms.

The expanded features include, for example, USD_NGN², Propane_NGN², USD_NGN × Propane_NGN, Month × Year and Day_of_Week².

The Linear Regression algorithm then learns coefficients for these expanded features.

### 9.3 Model Architecture

The machine-learning pipeline consists of two major components:

1. PolynomialFeatures(degree=2)

Transforms the original five input features into polynomial features.

2. LinearRegression()

Learns the relationship between the transformed features and the LPG selling price.

The complete pipeline is:

PolynomialFeatures(2) → LinearRegression()

### 9.4 Training and Testing

An 80:20 train-test split was adopted using Scikit-learn's train_test_split() with random_state=42. The default random shuffling is enabled.

The model was trained on 80% of the usable observations and evaluated on the remaining 20% after excluding rows missing any required feature or target.

Although the dataset was sorted by date before splitting, the split is not chronological. Consequently, the reported metrics represent performance on a randomized historical holdout, not a verified future-period forecast.

## 10. Model Evaluation Metrics

Three evaluation metrics were selected.

### 10.1 Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted LPG prices.

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
$$

A lower MAE indicates better predictive accuracy.

### 10.2 Root Mean Squared Error (RMSE)

RMSE measures prediction errors while giving greater weight to larger errors.

$$
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
$$

A lower RMSE indicates better performance.

### 10.3 Coefficient of Determination (R²)

R² measures how much of the variation in the target variable is explained by the model.

$$
R^2=1-\frac{\sum(y_i-\hat y_i)^2}
{\sum(y_i-\bar y)^2}
$$

A value closer to 1 generally indicates stronger explanatory performance.

## 11. Model Results

### 11.1 Model B: Linear Regression

The polynomial Linear Regression experiment produced the following results:

| Evaluation Metric | Result |
|---|---:|
| MAE | ₦55.80/kg |
| RMSE | ₦73.54/kg |
| R² | 0.723 |

Interpretation:

- The MAE indicates an average absolute prediction error of approximately ₦55.80 per kilogram.
- The RMSE indicates the model's root mean squared prediction error was approximately ₦73.54 per kilogram.
- The R² score indicates that the model explained approximately 72.3% of the variation in the test observations.

These results indicate that the model captures some historical price relationships but still has considerable room for improvement.

### 11.2 Model A: Random Forest Regressor

Model A is designed to investigate the predictive contribution of the Numerical features and the Categorical features

| Evaluation Metric | Result |
|---|---:|
| MAE | ₦137.55 |
| RMSE | ₦2,937.96 |
| R² | 0.971 |

Interpretation:

- The MAE indicates an average absolute prediction error of approximately ₦137.55 per transaction.
- The RMSE indicates the model's root mean squared prediction error was approximately ₦2,937.96 per transaction.
- The R² score indicates that the model explained approximately 97.1% of the variation in the test observations.

## 12 MODEL EXPORT AND ONNX CONVERSION

After training and evaluating Model B, the complete Scikit-learn pipeline was converted into the ONNX format.

ONNX (Open Neural Network Exchange) is a model format that supports interoperability between different machine-learning frameworks and deployment environments.

The conversion was performed using:

skl2onnx

onnx

FloatTensorType

The input tensor was defined with five features and a dynamic batch dimension.

Input shape:

[None, 5]

Data type:

float32

The exported model was saved as:

model.onnx

### 12.1 ONNX Model Validation

After exporting the model, the ONNX file was loaded using the ONNX Python package.

The model was checked using:

onnx.checker.check_model(onnx_model)

The validation process returned:

ONNX model is valid!

This confirmed that the exported model passed the ONNX structural validation check.

## 13 APPLICATION DEVELOPMENT AND DEPLOYMENT

<img width="548" height="1204" alt="Screenshot_25-12-2026_173532_127 0 0 1" src="https://github.com/user-attachments/assets/4bc97f1f-2eba-4d27-8117-b739a18b0194" />


*Figure 3: Screenshot of the updated inference interface. The captured browser could not load the ONNX Runtime CDN, so this image documents the interface and its error state, not a successful prediction.*

The trained ONNX model was integrated into a web application using HTML, CSS, and JavaScript.

The application uses ONNX Runtime Web to execute the trained machine-learning model directly in the browser. The ONNX model and historical propane data are embedded within the HTML file.

### 13.1 Application Inputs

The application provides two input fields:

- USD/NGN Exchange Rate
- Prediction Date (calendar)

Users enter or select the required values before initiating a prediction.

The month, day of the week and year are automatically extracted from the selected date. The propane price is retrieved from the embedded historical dataset using the latest available record on or before the selected date. It is converted into NGN/kg using the user-provided exchange rate and is processed in the background without requiring manual input.

### 13.2 Prediction Process

When the user clicks the prediction button, JavaScript collects the exchange rate and prediction date. It calculates the calendar features and converts the historical propane quote using:

**Propane_NGN = (Historical propane price in USD/gallon ÷ 1.866) × USD_NGN**

The model receives the following five features in the exact notebook order:

| Feature | Input source |
|---|---|
| USD_NGN | User input |
| Propane_NGN | Automatically calculated from historical data |
| Month | Automatically extracted from the date (1–12) |
| Day_of_Week | Automatically extracted from the date (Monday = 0) |
| Year | Automatically extracted from the date |

The values are converted into a Float32Array and passed into an ONNX tensor.

The tensor has the shape:

`[1, 5]`

The application then executes the ONNX inference session and retrieves the predicted output.

The prediction is displayed on the dashboard in Nigerian Naira per kilogram.

### 13.3 Application Workflow

The application follows this workflow:

1. The browser loads the web application.
2. ONNX Runtime Web initializes.
3. The application loads the embedded trained model and historical propane data.
4. The user supplies the exchange rate and prediction date.
5. JavaScript retrieves the applicable historical propane quote and calculates the calendar features.
6. JavaScript converts the five inputs into the required tensor format.
7. ONNX Runtime Web executes the trained model.
8. The model generates a predicted LPG selling price.
9. The result is displayed in the application.

### 13.4 SYSTEM ARCHITECTURE

The application consists of two major development stages.

Stage One: Machine Learning Development

Historical LPG, exchange-rate and propane-price datasets are processed using Python. The selected features are used to train and evaluate the Polynomial Linear Regression model.

The trained pipeline is exported into ONNX format.

Stage Two: Web Application Deployment

The exported ONNX model and historical propane data are embedded in a JavaScript application. Users provide the exchange rate and prediction date, and the model returns an estimated LPG price.

The overall architecture is:

Historical Datasets → Data Preprocessing → Feature Selection → Polynomial Regression → Model Evaluation → ONNX Export → JavaScript Integration → LPG Price Prediction

```mermaid
flowchart TD
    A[USD/NGN exchange rate] --> D[Feature preparation]
    B[Prediction date] --> D
    C[Embedded historical propane data] --> D
    D --> E[Five-feature Float32 tensor]
    E --> F[ONNX Runtime Web]
    F --> G[Predicted LPG price in NGN/kg]
```

### 13.5 HOW TO USE THE APPLICATION

The application is designed to be straightforward.

1. Open the LPG Price Prediction application in a modern web browser.
2. Wait for the model to load successfully.
3. Enter the USD/NGN exchange rate.
4. Select the relevant prediction date using the calendar.
5. Click the Predict LPG Price button.
6. View the estimated LPG selling price displayed in ₦/kg.

The propane price and calendar features are handled automatically in the background.

The application also includes a QR code generator. Enter the published application URL, click Generate QR Code and scan the generated code using a mobile device. The QR code can also be downloaded.

### 13.6 SYSTEM REQUIREMENTS

Software Requirements

- Windows, Linux, or macOS operating system.
- Visual Studio Code or another code editor (for development).
- Modern web browser with WebAssembly support.
- Python environment and required machine-learning libraries (for model development).
- ONNX Runtime Web and working internet access to the configured CDN.
- Live Server extension or another local HTTP server (recommended for local testing).

A separate ONNX file is not required for this embedded version. If the runtime fails to load, check network access to the configured CDN before attempting prediction.

## 14. Tools and Technologies

The following tools and libraries were used or selected for the project:

| Technology | Application |
|---|---|
| Python | Main programming language |
| Pandas | Data cleaning and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Scikit-learn | Machine-learning development and evaluation |
| Jupyter Notebook | Development environment |
| CSV and Excel | Dataset storage and exchange |
| ONNX | Portable Model Representation |
| HTML | Web Application Structure |
| CSS | User Interface Styling|
| JavaScript | Application Logic and Inference|
| ONNX Runtime Web | Browser-based model execution |
| QRCode.js | Application URL QR code generation |

## 15. Limitations of the Project

Several limitations should be considered.

1. **Limited observations:** The daily aggregated dataset contains 317 aggregated sales observations (before final feature filtering), which is relatively small for robust forecasting.

2. **Missing economic variables:** Although a propane price feature is included, depot prices, transportation costs, butane prices and supply conditions were not included.

3. **Incomplete calendar coverage:** The dataset contains dates with recorded sales rather than a continuous daily time series.

4. **Historical propane representation:** The embedded data contains 522 observations from 8 November 2024 to 15 December 2026. Dates earlier than the first available observation cannot be processed; later dates use the latest available historical quote, not a forecast of future propane prices.

5. **Model limitations:** Polynomial Linear Regression may not fully capture complex LPG market behaviour and can produce unreliable extrapolations outside the training range.

6. **Generalisation:** The model has only been evaluated on a randomized historical test sample. Performance may change under different market conditions.

7. **Evaluation design:** A randomized holdout does not establish forward forecasting accuracy. Model A uses quantity and unit price, which may closely determine transaction revenue; its high R² should not be interpreted as evidence of future sales forecasting.

8. **Date consistency:** Ambiguous source-date parsing may affect the reported EDA and model results. Verify date formats and retrain before operational use.

9. **Browser validation:** The uploaded screenshot records a runtime-loading error. Structural ONNX validation passed in the notebook, but browser inference and numerical parity with Python have not been independently confirmed.

## 16. Recommendations

To improve the predictive performance of the project, the following recommendations are proposed:

- Obtain additional historical LPG price records.
- Include Nigerian depot and wholesale prices.
- Extend the coverage of international LPG benchmark prices, including butane.
- Investigate transportation and distribution costs.
- Include relevant supply and demand indicators.
- Evaluate additional feature combinations.
- Apply chronological cross-validation and compare against a persistence baseline.
- Verify consistent date parsing and browser/Python prediction parity.
- Investigate direct multi-horizon forecasting.
- Monitor model performance as new sales data becomes available.

Particular attention should be given to improving the quality and availability of economic variables that influence Nigerian LPG pricing.

## 17. Conclusion

This project demonstrates the application of Python-based data science and supervised machine learning to Gombe LPG retail price prediction.

Historical LPG sales records were integrated with USD/NGN exchange-rate and propane-price information, cleaned and aggregated into daily observations.

Feature engineering was then applied to develop two modelling approaches: a Random Forest Regressor for transaction-level sales amounts and a Polynomial Linear Regression model for LPG retail prices.

A Polynomial Linear Regression model was developed using historical LPG price information as the target and five selected economic and calendar-related features.

The trained model was successfully exported into ONNX format and validated. It was subsequently integrated into a browser-based application using HTML, CSS, JavaScript, and ONNX Runtime Web.

The application provides an accessible interface through which users can enter an exchange rate and select a prediction date to obtain estimated LPG prices per kilogram. The propane and calendar features are processed automatically in the background.

The project demonstrates how machine-learning models developed in Python can be deployed into practical web applications, making predictive analytics more accessible to users in the Nigerian LPG market.

Ultimately, the project aims to develop a practical data-driven approach to understanding and forecasting LPG retail price movements in Gombe.

---


**Primary Research Direction:** Gombe LPG Retail Price Prediction Using Linear Regression

**Prepared as:** Data Science and Machine Learning Project Documentation
