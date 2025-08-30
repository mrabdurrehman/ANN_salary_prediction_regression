# salary_ann.py

import streamlit as st
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt

st.title("💼 ANN Project - Salary Prediction with Regression")

# =======================
# Versions Info
# =======================
st.subheader("📌 Versions")
st.write("✅ TensorFlow version:", tf.__version__)

try:
    st.write("✅ Keras version (from tf):", tf.keras.__version__)
except AttributeError:
    import keras
    import importlib.metadata
    keras_version = importlib.metadata.version("keras")
    st.write("✅ Keras version (standalone):", keras_version)

# =======================
# 1. Load Dataset
# =======================
st.subheader("📌 Data Loading")
data = pd.read_csv("Churn_Modelling.csv")
st.write("Dataset Preview:", data.head())

# Define features and target (Salary)
# Define features and target (Salary)
X = data.drop(columns=["RowNumber", "CustomerId", "Surname", "EstimatedSalary", "Exited"])
y = data["EstimatedSalary"]


# Encode categorical columns
le_geo = LabelEncoder()
le_gender = LabelEncoder()

X["Geography"] = le_geo.fit_transform(X["Geography"])
X["Gender"] = le_gender.fit_transform(X["Gender"])

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =======================
# 2. Build ANN Regression Model
# =======================
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
    layers.Dense(32, activation="relu"),
    layers.Dense(1)  # Regression output (no activation)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
st.success("✅ Regression Model compiled successfully!")

# =======================
# 3. Train Model
# =======================
st.subheader("📌 Training Progress")
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=32,
    verbose=0
)

# Plot Training History
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# Mean Absolute Error
ax[0].plot(history.history['mae'], label='Train MAE')
ax[0].plot(history.history['val_mae'], label='Val MAE')
ax[0].set_title("Mean Absolute Error")
ax[0].legend()

# Loss (MSE)
ax[1].plot(history.history['loss'], label='Train Loss')
ax[1].plot(history.history['val_loss'], label='Val Loss')
ax[1].set_title("Mean Squared Error")
ax[1].legend()

st.pyplot(fig)

# =======================
# 4. Evaluate Model
# =======================
loss, mae = model.evaluate(X_test, y_test, verbose=0)
st.subheader("📌 Final Evaluation")
st.write(f"✅ Test MAE: **{mae:.2f}** (Mean Absolute Error)")
st.write(f"✅ Test MSE: **{loss:.2f}** (Mean Squared Error)")

# =======================
# 5. Predict Salary for User Input
# =======================
st.subheader("📌 Predict Employee Salary")

# Simple input fields
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
geography = st.selectbox("Geography", le_geo.classes_)
gender = st.selectbox("Gender", le_gender.classes_)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
tenure = st.slider("Tenure (Years)", 0, 10, 5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
num_products = st.slider("Number of Products", 1, 4, 2)
has_cr_card = st.radio("Has Credit Card?", [0, 1])
is_active_member = st.radio("Is Active Member?", [0, 1])

# Prepare input
input_df = pd.DataFrame([{
    "CreditScore": credit_score,
    "Geography": le_geo.transform([geography])[0],
    "Gender": le_gender.transform([gender])[0],
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": num_products,
    "HasCrCard": has_cr_card,
    "IsActiveMember": is_active_member
}])

input_scaled = scaler.transform(input_df)

# Predict
if st.button("🔮 Predict Salary"):
    salary_pred = model.predict(input_scaled)[0][0]
    st.success(f"💰 Predicted Salary: **{salary_pred:,.2f}**")
