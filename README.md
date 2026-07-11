# 🌸 Classiflora

A machine learning web application that classifies iris flower species — **Setosa**, **Versicolor**, and **Virginica** — from sepal and petal measurements. Built to demonstrate a complete, honest ML workflow: data exploration, multi-model training, fair evaluation, and an interactive prediction interface.

**Live app:** _add your Streamlit Cloud link here after deployment_
**Repository:** github.com/hadiaamir0/classiflora

---

## Overview

classiflora takes the classic Iris dataset and turns it into a full interactive tool rather than a single script. Instead of relying on one algorithm, it trains four different classifiers on the same data and compares them transparently, so the "best" model is chosen on evidence rather than assumption.

## Features

| Page | What it does |
|---|---|
| **Predict** | Choose a trained model, adjust flower measurements via sliders, and get a live species prediction with confidence scores |
| **Dataset & EDA** | Explore the raw dataset — summary statistics, scatter plots, and feature distributions by species |
| **Model Comparison** | Side-by-side accuracy, precision, recall, and F1 score across all four models |
| **About** | Project summary and tech stack |

## Models compared

- K-Nearest Neighbors (KNN)
- Logistic Regression
- Decision Tree
- Support Vector Machine (SVM)

Each model is trained on an identical 80/20 train-test split with standardized features, so comparisons are fair.

## Tech stack

**Language:** Python
**ML:** scikit-learn
**Data handling:** pandas
**Interface:** Streamlit
**Visualization:** Plotly


```

The project separates concerns deliberately: `data_loader.py` and `models.py` contain no interface code and know nothing about Streamlit — they can be reused or tested independently. `app.py` only handles what's displayed on screen.

## Installation & local setup

```bash
git clone https://github.com/hadiaamir0/iris-insight.git
cd iris-insight
pip install -r requirements.txt
streamlit run app.py
```

The app will open automatically in your browser at `localhost:8501`.

## Deployment

Deployed via [Streamlit Community Cloud](https://share.streamlit.io), connected directly to this GitHub repository. Any push to `main` redeploys automatically.

## Dataset

The classic [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset) — 150 samples, 3 balanced classes, 4 numeric features (sepal length/width, petal length/width), loaded directly via `scikit-learn`.

## Future improvements

- Add cross-validation for more robust model scoring
- Allow CSV upload for batch predictions
- Add model explainability (e.g. feature importance)

## Author

**Hadia Amir**
BS Computer Science, University of Central Punjab

