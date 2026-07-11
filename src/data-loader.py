"""
data_loader.py

Handles everything related to getting and preparing the data.
This file's only job is data — it doesn't know or care about
training models or building web pages.
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd


def get_data():
    """Loads the iris dataset and returns it as a pandas DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    return df, iris


def prepare_data(df, iris, test_size=0.2):
    """Splits data into train/test sets and scales the features."""
    X = df[iris.feature_names]
    y = df['species']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
