# Frontend Documentation - Customer Churn App

## Overview
This directory contains a Streamlit-based web application (`app.py`) designed to interface with the pre-trained Customer Churn Prediction model (`model.pkl`). The app provides a user-friendly way to input customer details and receive real-time churn predictions.

## UI Structure
The user interface is built using Streamlit and features a clean, responsive layout. It is divided into the following sections:
- **Header:** Displays the application title and a brief description of its purpose.
- **Input Form:** Contains two side-by-side columns to capture customer profile features.
- **Predict Button & Output Area:** A button that triggers the inference process and dynamically displays the result using Streamlit's alert components (success/error).

## Input Fields Map
The UI focuses on the five primary features most indicative of customer churn, mapping directly to the underlying model's expected schema:

1. **Tenure (Months):** A slider ranging from 0 to 72 months. Maps to the `Tenure` numeric feature in the pipeline.
2. **Monthly Charges ($):** A number input for the customer's monthly bill. Maps to `MonthlyCharges`.
3. **Total Charges ($):** A number input for the customer's lifetime bill. Maps to `TotalCharges`.
4. **Contract Type:** A select box for the billing cycle (`Month-to-month`, `One year`, `Two year`). Maps to the categorical `Contract` feature.
5. **Internet Service:** A select box for the internet tier (`DSL`, `Fiber optic`, `No`). Maps to the categorical `InternetService` feature.

*(Note: The model pipeline was trained on additional demographic and service features. To ensure seamless predictions without cluttering the UI, the app automatically populates the remaining 14 background features with sensible baseline defaults before sending the data to the model.)*

## How to Run the App

1. Ensure your Python environment has the necessary dependencies installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the Streamlit application from the terminal:
   ```bash
   streamlit run app.py
   ```
3. A local server will start, and your default web browser will automatically open the application (typically at `http://localhost:8501`).
4. Adjust the inputs as desired and click **Predict Churn** to see the model's output.
