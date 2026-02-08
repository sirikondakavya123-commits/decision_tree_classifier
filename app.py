import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(page_title="Iris Flower Prediction", layout="centered")

st.title("🌸 Iris Flower Prediction using Decision Tree Classifier")

# Load Iris dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=[
        "Sepal Length (cm)",
        "Sepal Width (cm)",
        "Petal Length (cm)",
        "Petal Width (cm)"
    ]
)
y = iris.target

# Show dataset
if st.checkbox("Show Dataset"):
    st.dataframe(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Hyperparameter grid
param_grid = {
    "criterion": ["gini", "entropy", "log_loss"],
    "splitter": ["best", "random"],
    "max_depth": [1, 2, 3, 4, 5],
    "max_features": ["sqrt", "log2"]
}

# Model training with GridSearchCV
dt = DecisionTreeClassifier(random_state=42)
grid = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy"
)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# Model evaluation
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("📊 Model Performance")
st.write(f"**Accuracy:** {accuracy:.2f}")
st.write("**Best Hyperparameters:**")
st.json(grid.best_params_)

# Prediction section
st.subheader("🔍 Predict Iris Flower")

sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)

if st.button("Predict"):
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=[
            "Sepal Length (cm)",
            "Sepal Width (cm)",
            "Petal Length (cm)",
            "Petal Width (cm)"
        ]
    )

    prediction = best_model.predict(input_data)
    predicted_class = iris.target_names[prediction[0]]

    st.success(f"🌼 Predicted Iris Flower: **{predicted_class}**")
