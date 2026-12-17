
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Fruit Classification",
    page_icon="🍎",
    layout="centered"
)

st.title("🍎 Fruit Classification Using KNN")
st.write("Predict whether a fruit is an Apple or Orange.")

# Load dataset
csv_files = list(Path(".").glob("fruit_classification_100_records*.csv"))

if not csv_files:
    st.error("Dataset CSV file not found. Please add it to the repository.")
    st.stop()

df = pd.read_csv(csv_files[0])

# Prepare features and target
X = df[['Weight_g', 'Size_cm']]
y = df['Fruit']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train KNN model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train_scaled, y_train)

# Model accuracy
predictions = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, predictions)

st.success("KNN Model Trained Successfully!")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

st.divider()

# User input
st.subheader("Enter New Fruit Details")

weight = st.number_input(
    "Fruit Weight (grams)",
    min_value=1.0,
    max_value=1000.0,
    value=145.0
)

size = st.number_input(
    "Fruit Size (cm)",
    min_value=0.1,
    max_value=30.0,
    value=6.7
)

# Prediction
if st.button("Predict Fruit", type="primary"):
    new_fruit = pd.DataFrame({
        'Weight_g': [weight],
        'Size_cm': [size]
    })

    scaled_fruit = scaler.transform(new_fruit)
    result = model.predict(scaled_fruit)[0]

    st.subheader("Prediction Result")

    if result == "Apple":
        st.success("🍎 Predicted Fruit: Apple")
    else:
        st.success("🍊 Predicted Fruit: Orange")

    st.write("Input Details:")
    st.dataframe(new_fruit)
