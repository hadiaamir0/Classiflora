"""
app.py

The web app (frontend). Has 4 pages, switchable from the sidebar:
Predict, Dataset & EDA, Model Comparison, About.
It imports all its real logic from data_loader.py and models.py —
this file only handles what's shown on screen.

Run with:  streamlit run app.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px

from data_loader import get_data, prepare_data
from models import train_all_models, compare_models

st.set_page_config(page_title="Iris Insight", page_icon="🌸", layout="wide")

# ---------------- Sidebar navigation ----------------
st.sidebar.title("🌸 Iris Insight")
st.sidebar.caption("Iris Species Predictor · ML")
page = st.sidebar.radio("Navigate", ["Predict", "Dataset & EDA", "Model Comparison", "About"])


# ---------------- Load data + train models once, then reuse ----------------
@st.cache_data
def load_everything():
    df, iris = get_data()
    X_train, X_test, y_train, y_test, scaler = prepare_data(df, iris)
    models = train_all_models(X_train, y_train)
    comparison = compare_models(models, X_test, y_test)
    return df, iris, scaler, models, comparison

df, iris, scaler, models, comparison = load_everything()


# ================= PAGE 1: PREDICT =================
if page == "Predict":
    st.title("🌸 Predict a Flower's Species")
    st.write("Adjust the measurements and pick a model to see a live prediction.")

    model_name = st.selectbox("Choose a model", list(models.keys()))
    model = models[model_name]

    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8)
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0)
    with col2:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.3)
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=iris.feature_names
    )
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    species_name = iris.target_names[prediction]

    st.subheader(f"Predicted species: **{species_name}**")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_scaled)[0]
        prob_df = pd.DataFrame({"Species": iris.target_names, "Confidence": probabilities})
        fig = px.bar(prob_df, x="Species", y="Confidence", color="Species", range_y=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(f"{model_name} doesn't output confidence scores — only a direct prediction.")


# ================= PAGE 2: DATASET & EDA =================
elif page == "Dataset & EDA":
    st.title("📊 Dataset & Exploratory Data Analysis")
    st.write("Before training any model, it's worth understanding the data itself.")

    st.write("### Raw data sample")
    st.dataframe(df.head(10))

    st.write("### Summary statistics")
    st.dataframe(df.describe())

    df_named = df.copy()
    df_named['species'] = df_named['species'].map(dict(enumerate(iris.target_names)))

    st.write("### Petal length vs. petal width")
    fig1 = px.scatter(df_named, x="petal length (cm)", y="petal width (cm)", color="species")
    st.plotly_chart(fig1, use_container_width=True)

    st.write("### Sepal length vs. sepal width")
    fig2 = px.scatter(df_named, x="sepal length (cm)", y="sepal width (cm)", color="species")
    st.plotly_chart(fig2, use_container_width=True)

    st.write("### Feature distributions")
    feature = st.selectbox("Choose a feature to inspect", iris.feature_names)
    fig3 = px.histogram(df_named, x=feature, color="species", barmode="overlay")
    st.plotly_chart(fig3, use_container_width=True)


# ================= PAGE 3: MODEL COMPARISON =================
elif page == "Model Comparison":
    st.title("⚖️ Model Comparison")
    st.write("Multiple algorithms trained on the same data, compared honestly side by side.")

    st.dataframe(comparison, use_container_width=True)

    fig = px.bar(comparison, x="Model", y="Accuracy", color="Model", range_y=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    best_model = comparison.iloc[0]
    st.success(f"Best performing model: **{best_model['Model']}** with {best_model['Accuracy']:.2%} accuracy")


# ================= PAGE 4: ABOUT =================
else:
    st.title("ℹ️ About This Project")
    st.markdown("""
    **Iris Insight** is a machine learning app that classifies iris flowers
    (Setosa, Versicolor, Virginica) from 4 measurements.

    **What it does**
    - Trains and fairly compares multiple classification algorithms
    - Lets you explore the dataset visually before any model touches it
    - Predicts a species live from your own input, with confidence scores

    **Built with:** Python, scikit-learn, pandas, Streamlit, Plotly

    **Author:** Hadia Amir
    """)
