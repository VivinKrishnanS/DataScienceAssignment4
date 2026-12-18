
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FruitVision | Smart Classification",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM SUNSET THEME
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #FFF8F0,
        #FFF0E3,
        #FFE7D5
    );
    color: #49291F;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #6D291C,
        #9D3F25,
        #C75A2A
    );
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1350px;
}

.hero {
    background: linear-gradient(
        120deg,
        #B84220,
        #ED7136,
        #FF9B54
    );
    padding: 38px;
    border-radius: 23px;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(160,65,30,0.18);
    transition: all 0.3s ease;
}

.hero:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 35px rgba(160,65,30,0.28);
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #FFF0E5;
    font-size: 16px;
}

.hero-label {
    color: #FFE1CA;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    font-size: 23px;
    font-weight: 800;
    color: #9E3E24;
    margin-top: 25px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #FFFFFF,
        #FFF0E5
    );
    border: 1px solid #F4C6A7;
    padding: 20px;
    border-radius: 17px;
    box-shadow: 0 7px 20px rgba(125,55,25,0.08);
    transition: all 0.3s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-5px);
    border-color: #E8753E;
    box-shadow: 0 10px 25px rgba(220,100,45,0.15);
}

div[data-testid="stMetricLabel"] {
    color: #9B634B;
}

div[data-testid="stMetricValue"] {
    color: #A63E20;
    font-weight: 800;
}

.stButton button {
    background: linear-gradient(
        90deg,
        #C84E25,
        #F18443
    );
    color: white;
    border: none;
    border-radius: 11px;
    padding: 11px 22px;
    font-weight: 700;
    transition: all 0.3s ease;
}

.stButton button:hover {
    background: linear-gradient(
        90deg,
        #A83A1D,
        #E76D34
    );
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 7px 20px rgba(200,78,37,0.25);
}

div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input {
    background: #FFFFFF;
    color: #49291F;
    border: 1px solid #E9B99A;
    border-radius: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #F0C5A7;
    border-radius: 12px;
}

div[data-testid="stTabs"] button {
    color: #99543B;
    font-weight: 700;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #C84E25;
}

.info-card {
    background: linear-gradient(
        145deg,
        #FFFFFF,
        #FFF0E5
    );
    border: 1px solid #F1C5A6;
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #C84E25;
}

.info-card p {
    color: #79513E;
}

.footer {
    text-align: center;
    color: #A16B51;
    padding: 25px 0 5px 0;
    font-size: 13px;
}

.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #E75F2B,
        #FFAD62
    );
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown("# 🍎 FruitVision")

st.sidebar.caption(
    "SMART FRUIT CLASSIFICATION SYSTEM"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "🔍 Fruit Prediction",
        "📊 Model Analytics",
        "📁 Dataset Explorer",
        "ℹ️ About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🧠 MODEL INFORMATION")

st.sidebar.info("""
Algorithm: K-Nearest Neighbors

Features:
- Fruit Weight (grams)
- Fruit Size (cm)

Target:
- Apple
- Orange

Scaling:
StandardScaler
""")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🍊 PROJECT THEME")
st.sidebar.caption("Sunset Orange • Coral • Cream")


# ==================================================
# PLOT DESIGN FUNCTION
# ==================================================

def style_chart(fig, ax):

    fig.patch.set_facecolor("#FFF8F0")
    ax.set_facecolor("#FFF8F0")

    ax.tick_params(
        colors="#70432F"
    )

    ax.xaxis.label.set_color("#70432F")
    ax.yaxis.label.set_color("#70432F")

    ax.title.set_color("#B84220")

    for spine in ax.spines.values():
        spine.set_color("#E9B99A")

    ax.grid(
        axis="y",
        alpha=0.2,
        color="#C58A68"
    )

    return fig


# ==================================================
# LOAD DATASET
# ==================================================

csv_files = list(
    Path(".").glob(
        "fruit_classification_100_records*.csv"
    )
)

if not csv_files:

    st.error(
        "Dataset not found! Please add "
        "fruit_classification_100_records.csv "
        "to your GitHub repository."
    )

    st.stop()

try:

    df = pd.read_csv(csv_files[0])

except Exception as e:

    st.error(f"Unable to read dataset: {e}")
    st.stop()


# ==================================================
# DATA VALIDATION
# ==================================================

required_columns = [
    "Weight_g",
    "Size_cm",
    "Fruit"
]

if not all(
    col in df.columns for col in required_columns
):

    st.error(
        "Dataset must contain Weight_g, Size_cm "
        "and Fruit columns."
    )

    st.stop()


data = df[required_columns].copy()

data["Weight_g"] = pd.to_numeric(
    data["Weight_g"],
    errors="coerce"
)

data["Size_cm"] = pd.to_numeric(
    data["Size_cm"],
    errors="coerce"
)

data = data.replace(
    [np.inf, -np.inf],
    np.nan
).dropna()

data["Fruit"] = data["Fruit"].astype(str).str.strip()

if len(data) < 5:

    st.error(
        "At least 5 valid fruit records are required."
    )

    st.stop()

if data["Fruit"].nunique() < 2:

    st.error(
        "Dataset must contain at least two fruit classes."
    )

    st.stop()

if data["Fruit"].value_counts().min() < 2:

    st.error(
        "Each fruit class must contain at least 2 records."
    )

    st.stop()


# ==================================================
# FEATURE AND TARGET
# ==================================================

X = data[
    ["Weight_g", "Size_cm"]
]

y = data["Fruit"]


# ==================================================
# TRAIN KNN MODEL
# ==================================================

try:

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    k = min(3, len(X_train))

    model = KNeighborsClassifier(
        n_neighbors=k
    )

    model.fit(
        X_train_scaled,
        y_train
    )

    predictions = model.predict(
        X_test_scaled
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    classes = model.classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=classes
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

except Exception as e:

    st.error(
        f"Model training failed: {e}"
    )

    st.stop()


# ==================================================
# HERO HEADER
# ==================================================

st.markdown("""
<div class="hero">

    <div class="hero-label">
        MACHINE LEARNING • CLASSIFICATION PROJECT
    </div>

    <h1>🍎 FruitVision AI</h1>

    <p>
        Discover the fruit behind every measurement.
        Use Machine Learning to classify Apples and Oranges
        based on their weight and size.
    </p>

</div>
""", unsafe_allow_html=True)


# ==================================================
# DASHBOARD PAGE
# ==================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">📊 Fruit Classification Overview</div>',
        unsafe_allow_html=True
    )

    apple_count = int(
        (data["Fruit"].str.lower() == "apple").sum()
    )

    orange_count = int(
        (data["Fruit"].str.lower() == "orange").sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "🍎 Total Records",
        f"{len(data):,}"
    )

    c2.metric(
        "🍏 Apple Records",
        f"{apple_count:,}"
    )

    c3.metric(
        "🍊 Orange Records",
        f"{orange_count:,}"
    )

    c4.metric(
        "🎯 Model Accuracy",
        f"{accuracy*100:.2f}%"
    )

    # Fruit distribution

    st.markdown(
        '<div class="section-title">🍉 Fruit Distribution</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        counts = data["Fruit"].value_counts()

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.pie(
            counts.values,
            labels=counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=["#F18443", "#E4A43C"],
            wedgeprops={
                "width": 0.45,
                "edgecolor": "#FFF8F0"
            },
            textprops={
                "color": "#49291F",
                "fontsize": 11
            }
        )

        ax.set_title(
            "Fruit Category Distribution",
            fontsize=14,
            fontweight="bold"
        )

        fig = style_chart(fig, ax)

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

    with right:

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        bars = ax.bar(
            counts.index,
            counts.values,
            color=["#F18443", "#E4A43C"],
            width=0.55
        )

        ax.set_title(
            "Fruit Count Comparison",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_ylabel("Number of Records")

        for bar in bars:

            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                str(int(bar.get_height())),
                ha="center",
                color="#70432F",
                fontweight="bold"
            )

        fig = style_chart(fig, ax)

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

    # Weight vs size scatter

    st.markdown(
        '<div class="section-title">⚖️ Weight vs Size Analysis</div>',
        unsafe_allow_html=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for fruit, color in [
        ("Apple", "#D94F3D"),
        ("Orange", "#F29B38")
    ]:

        subset = data[
            data["Fruit"].str.lower() == fruit.lower()
        ]

        if not subset.empty:

            ax.scatter(
                subset["Weight_g"],
                subset["Size_cm"],
                label=fruit,
                color=color,
                s=85,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.6
            )

    ax.set_xlabel("Fruit Weight (grams)")
    ax.set_ylabel("Fruit Size (cm)")
    ax.set_title("Fruit Weight and Size Distribution")

    ax.legend(
        facecolor="#FFFFFF",
        edgecolor="#E9B99A",
        labelcolor="#70432F"
    )

    fig = style_chart(fig, ax)

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    st.success(
        "Fruit classification model trained successfully!"
    )


# ==================================================
# FRUIT PREDICTION PAGE
# ==================================================

elif page == "🔍 Fruit Prediction":

    st.markdown(
        '<div class="section-title">🔍 Predict Your Fruit</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter the fruit measurements below and let "
        "our KNN model identify the fruit."
    )

    st.markdown(
        '<div class="info-card"><h3>🍎 Fruit Information</h3>'
        '<p>Provide the weight and size of your fruit '
        'to get an AI-powered prediction.</p></div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        weight = st.number_input(
            "⚖️ Fruit Weight (grams)",
            min_value=1.0,
            max_value=1000.0,
            value=145.0,
            step=1.0
        )

    with col2:

        size = st.number_input(
            "📏 Fruit Size (cm)",
            min_value=0.1,
            max_value=30.0,
            value=6.7,
            step=0.1
        )

    st.markdown("---")

    if st.button(
        "🍊 Predict Fruit",
        type="primary",
        use_container_width=True
    ):

        new_fruit = pd.DataFrame({
            "Weight_g": [weight],
            "Size_cm": [size]
        })

        scaled_fruit = scaler.transform(
            new_fruit
        )

        result = model.predict(
            scaled_fruit
        )[0]

        probabilities = model.predict_proba(
            scaled_fruit
        )[0]

        confidence = max(probabilities) * 100

        st.markdown(
            '<div class="section-title">🎯 Prediction Result</div>',
            unsafe_allow_html=True
        )

        if str(result).lower() == "apple":

            st.markdown("""
            <div class="info-card">
                <h2 style="color:#C84E25;">
                    🍎 APPLE DETECTED!
                </h2>
                <p>
                    Your fruit has been classified as an Apple.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="info-card">
                <h2 style="color:#E68A27;">
                    🍊 ORANGE DETECTED!
                </h2>
                <p>
                    Your fruit has been classified as an Orange.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.metric(
            "🎯 Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(
            confidence / 100
        )

        # Probability results

        st.markdown(
            "### 📊 Class Probabilities"
        )

        probability_df = pd.DataFrame({
            "Fruit": classes,
            "Probability (%)": probabilities * 100
        })

        st.dataframe(
            probability_df,
            use_container_width=True,
            hide_index=True
        )

        # Probability chart

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        bars = ax.bar(
            classes.astype(str),
            probabilities * 100,
            color=[
                "#E85D3F" if str(c).lower() == "apple"
                else "#F2A13C"
                for c in classes
            ],
            width=0.5
        )

        ax.set_ylim(0, 110)

        ax.set_ylabel("Probability (%)")

        ax.set_title(
            "Fruit Classification Probability"
        )

        for bar in bars:

            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 2,
                f"{bar.get_height():.1f}%",
                ha="center",
                color="#70432F",
                fontweight="bold"
            )

        fig = style_chart(fig, ax)

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)

        # Input details

        st.markdown(
            "### 📋 Input Measurements"
        )

        st.dataframe(
            new_fruit,
            use_container_width=True,
            hide_index=True
        )

        # Download result

        prediction_result = new_fruit.copy()

        prediction_result["Predicted_Fruit"] = result

        prediction_result["Confidence"] = confidence

        st.download_button(
            "⬇️ Download Prediction",
            data=prediction_result.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="fruit_prediction.csv",
            mime="text/csv"
        )

        st.caption(
            "Confidence represents the proportion of "
            "nearest neighbours voting for the predicted class."
        )


# ==================================================
# MODEL ANALYTICS PAGE
# ==================================================

elif page == "📊 Model Analytics":

    st.markdown(
        '<div class="section-title">📊 KNN Model Analytics</div>',
        unsafe_allow_html=True
    )

    # Metrics

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "🎯 Accuracy",
        f"{accuracy*100:.2f}%"
    )

    c2.metric(
        "🧪 Test Records",
        len(y_test)
    )

    c3.metric(
        "🔢 K Neighbours",
        k
    )

    # Confusion matrix

    st.markdown("### 🔥 Confusion Matrix")

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    fig.patch.set_facecolor("#FFF8F0")

    ax.set_facecolor("#FFF8F0")

    image = ax.imshow(
        cm,
        cmap="YlOrBr"
    )

    for i in range(len(classes)):

        for j in range(len(classes)):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="#49291F",
                fontsize=16,
                fontweight="bold"
            )

    ax.set_xticks(
        range(len(classes))
    )

    ax.set_yticks(
        range(len(classes))
    )

    ax.set_xticklabels(
        classes,
        color="#70432F"
    )

    ax.set_yticklabels(
        classes,
        color="#70432F"
    )

    ax.set_xlabel("Predicted Fruit")
    ax.set_ylabel("Actual Fruit")

    ax.set_title(
        "Actual vs Predicted Classification"
    )

    fig.colorbar(image, ax=ax)

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    # Classification report

    st.markdown("### 📋 Classification Report")

    report_df = pd.DataFrame(
        classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )
    ).transpose().round(3)

    st.dataframe(
        report_df,
        use_container_width=True
    )

    # Actual vs predicted

    st.markdown("### 🔍 Actual vs Predicted")

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions
    })

    results["Correct"] = (
        results["Actual"] == results["Predicted"]
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Model Results",
        data=results.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="knn_model_results.csv",
        mime="text/csv"
    )


# ==================================================
# DATASET EXPLORER PAGE
# ==================================================

elif page == "📁 Dataset Explorer":

    st.markdown(
        '<div class="section-title">📁 Fruit Dataset Explorer</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Records",
        len(df)
    )

    c2.metric(
        "Valid Records",
        len(data)
    )

    c3.metric(
        "Removed Records",
        len(df) - len(data)
    )

    st.markdown("### 📋 Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True,
        height=350,
        hide_index=True
    )

    st.markdown("### 📈 Statistical Summary")

    st.dataframe(
        data[["Weight_g", "Size_cm"]].describe(),
        use_container_width=True
    )

    st.markdown("### ⚖️ Fruit Weight Comparison")

    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    data.boxplot(
        column="Weight_g",
        by="Fruit",
        ax=ax,
        grid=False
    )

    fig.suptitle("")

    ax.set_title(
        "Fruit Weight Distribution"
    )

    ax.set_xlabel("Fruit Category")
    ax.set_ylabel("Weight (grams)")

    fig = style_chart(fig, ax)

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    st.download_button(
        "⬇️ Download Clean Dataset",
        data=data.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="clean_fruit_dataset.csv",
        mime="text/csv"
    )


# ==================================================
# ABOUT PROJECT PAGE
# ==================================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="section-title">ℹ️ About FruitVision</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">

        <h2>🍎 FruitVision AI</h2>

        <p>
            FruitVision is a machine learning application
            that classifies fruits into categories using
            their physical measurements.
        </p>

        <h3>🧠 Algorithm Used</h3>

        <p>K-Nearest Neighbors (KNN)</p>

        <h3>📊 Input Features</h3>

        <ul>
            <li>Weight in grams</li>
            <li>Size in centimeters</li>
        </ul>

        <h3>🎯 Output Classes</h3>

        <ul>
            <li>Apple 🍎</li>
            <li>Orange 🍊</li>
        </ul>

        <h3>⚙️ Data Preprocessing</h3>

        <p>StandardScaler</p>

        <h3>🛠️ Technologies Used</h3>

        <ul>
            <li>Python</li>
            <li>Streamlit</li>
            <li>Pandas</li>
            <li>NumPy</li>
            <li>Scikit-learn</li>
            <li>Matplotlib</li>
        </ul>

    </div>
    """, unsafe_allow_html=True)

    st.success(
        "FruitVision AI is running successfully!"
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">

    🍎 <b>FruitVision AI</b>

    <br><br>

    Smart Fruit Classification Using K-Nearest Neighbors

    <br><br>

    Built with Python and Streamlit

    <br>

    © 2026 FruitVision | All Rights Reserved

</div>
""", unsafe_allow_html=True)
