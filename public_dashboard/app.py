import streamlit as st
import csv
import io

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Fraud Analytics",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# HISTORICAL PROJECT RESULTS
# ==========================================

PROJECT = {
    "name": "Credit Card Fraud Detection",
    "version": "1.0.0",
    "model": "Histogram Gradient Boosting",
    "dataset": "Worldline / ULB Credit Card Fraud",
    "source_records": 284807,
    "retained_records": 275663,
    "fraud_records": 492,
    "training_records": 165619,
    "validation_records": 55583,
    "test_records": 54461,
}

VALIDATION = {
    "average_precision": 0.748623,
    "roc_auc": 0.971849,
    "brier_score": 0.000466,
    "accuracy": 0.998705,
    "balanced_accuracy": 0.902959,
    "precision": 0.429907,
    "recall": 0.807018,
    "f1": 0.560976,
    "specificity": 0.998901,
}

TEST = {
    "average_precision": 0.725848,
    "roc_auc": 0.978935,
    "brier_score": 0.000614,
    "accuracy": 0.998623,
    "balanced_accuracy": 0.877854,
    "precision": 0.495575,
    "recall": 0.756757,
    "f1": 0.598930,
    "specificity": 0.998952,
    "mcc": 0.611768,
    "true_negative": 54330,
    "false_positive": 57,
    "false_negative": 18,
    "true_positive": 56,
}

# ==========================================
# CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 35px;
    font-weight: 800;
    color: #2563EB;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background-color: rgba(100, 116, 139, 0.08);
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🔍 Credit Card Fraud Analytics</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Historical Machine Learning Research Dashboard</div>',
    unsafe_allow_html=True
)

st.divider()

st.warning(
    "Educational research dashboard only. "
    "This application does not accept transactions, "
    "perform predictions, approve payments or prevent fraud. "
    "All displayed metrics are previously recorded historical results."
)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Overview",
        "Model Performance",
        "Confusion Matrix",
        "Validation vs Test",
        "Model Card"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")
st.sidebar.write("Project 16 of 25")
st.sidebar.write("Version 1.0.0")
st.sidebar.write("Classification Research")

st.sidebar.caption(
    "No trained model, transaction dataset, "
    "or prediction functionality is hosted."
)

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "This project investigates machine learning methods "
        "for identifying rare fraudulent transactions in a "
        "highly imbalanced historical credit card dataset."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original Transactions",
        f'{PROJECT["source_records"]:,}'
    )

    c2.metric(
        "Retained Transactions",
        f'{PROJECT["retained_records"]:,}'
    )

    c3.metric(
        "Fraud Labels",
        f'{PROJECT["fraud_records"]:,}'
    )

    c4.metric(
        "Independent Test",
        f'{PROJECT["test_records"]:,}'
    )

    st.divider()

    st.subheader("Research Methodology")

    stages = [
        "Data quality assessment",
        "Chronological train-validation-test split",
        "Exploratory data analysis",
        "Imbalanced classification",
        "Model comparison",
        "Hyperparameter selection",
        "Calibration and threshold selection",
        "Independent model evaluation",
    ]

    for i, stage in enumerate(stages, 1):
        st.write(f"**{i}.** {stage}")

    st.divider()

    st.subheader("Independent Test Results")

    a, b, c, d = st.columns(4)

    a.metric(
        "Average Precision",
        f'{TEST["average_precision"]:.2%}'
    )

    b.metric(
        "ROC-AUC",
        f'{TEST["roc_auc"]:.2%}'
    )

    c.metric(
        "Precision",
        f'{TEST["precision"]:.2%}'
    )

    d.metric(
        "Recall",
        f'{TEST["recall"]:.2%}'
    )

    st.info(
        "The independent test results were recorded once "
        "under the project's frozen evaluation protocol. "
        "The test results were not used to retune the model."
    )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Model Performance Analysis")

    st.write(
        "The following metrics summarize the final "
        "historical independent test evaluation."
    )

    metrics = {
        "Average Precision": TEST["average_precision"],
        "ROC-AUC": TEST["roc_auc"],
        "Accuracy": TEST["accuracy"],
        "Balanced Accuracy": TEST["balanced_accuracy"],
        "Precision": TEST["precision"],
        "Recall": TEST["recall"],
        "F1 Score": TEST["f1"],
        "Specificity": TEST["specificity"],
    }

    c1, c2 = st.columns(2)

    c1.metric(
        "Average Precision",
        f'{TEST["average_precision"]:.4f}'
    )

    c1.metric(
        "ROC-AUC",
        f'{TEST["roc_auc"]:.4f}'
    )

    c1.metric(
        "Brier Score",
        f'{TEST["brier_score"]:.6f}'
    )

    c1.metric(
        "Matthews Correlation",
        f'{TEST["mcc"]:.4f}'
    )

    c2.subheader("Performance Metrics")

    st.bar_chart(
        {
            "Test Score": {
                name: value
                for name, value in metrics.items()
            }
        },
        horizontal=True
    )

    st.caption(
        "Lower Brier score indicates better probabilistic "
        "calibration. Other displayed metrics generally "
        "increase with better performance."
    )

    st.subheader("Metric Definitions")

    definitions = {
        "Average Precision": "Measures precision-recall performance.",
        "ROC-AUC": "Measures ranking discrimination.",
        "Precision": "Fraction of predicted fraud alerts that were fraud-labelled.",
        "Recall": "Fraction of actual fraud labels detected.",
        "F1 Score": "Harmonic mean of precision and recall.",
        "Specificity": "Fraction of non-fraud records correctly identified.",
        "Accuracy": "Fraction of all classifications that were correct.",
        "Balanced Accuracy": "Average recall across both classes.",
        "Brier Score": "Mean squared error of predicted probabilities.",
        "MCC": "Correlation between actual and predicted binary labels."
    }

    for name, description in definitions.items():
        with st.expander(name):
            st.write(description)

# ==========================================
# CONFUSION MATRIX
# ==========================================

elif page == "Confusion Matrix":

    st.header("Independent Test Confusion Matrix")

    st.write(
        "The matrix describes the classification outcomes "
        "on the historical independent test dataset."
    )

    matrix = [
        {
            "Actual Class": "Non-fraud",
            "Predicted Non-fraud": TEST["true_negative"],
            "Predicted Fraud": TEST["false_positive"]
        },
        {
            "Actual Class": "Fraud",
            "Predicted Non-fraud": TEST["false_negative"],
            "Predicted Fraud": TEST["true_positive"]
        }
    ]

    st.dataframe(
        matrix,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Outcome Analysis")

    a, b = st.columns(2)

    a.metric(
        "True Negatives",
        f'{TEST["true_negative"]:,}'
    )

    b.metric(
        "True Positives",
        f'{TEST["true_positive"]:,}'
    )

    c, d = st.columns(2)

    c.metric(
        "False Positives",
        TEST["false_positive"]
    )

    d.metric(
        "False Negatives",
        TEST["false_negative"]
    )

    st.bar_chart(
        {
            "Number of Records": {
                "True Negative": TEST["true_negative"],
                "True Positive": TEST["true_positive"],
                "False Positive": TEST["false_positive"],
                "False Negative": TEST["false_negative"],
            }
        },
        horizontal=True
    )

    st.warning(
        "False positives can create unnecessary investigations. "
        "False negatives represent missed historical fraud labels. "
        "Both outcomes matter."
    )

# ==========================================
# VALIDATION VS TEST
# ==========================================

elif page == "Validation vs Test":

    st.header("Validation vs Independent Test")

    st.write(
        "Compare the model's development validation results "
        "against its final independent test results."
    )

    comparison_metrics = [
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "brier_score",
    ]

    rows = []

    for metric in comparison_metrics:

        rows.append({
            "Metric": metric.replace("_", " ").title(),
            "Development Validation": VALIDATION[metric],
            "Independent Test": TEST[metric]
        })

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Average Precision Comparison")

    st.bar_chart({
        "Average Precision": {
            "Validation": VALIDATION["average_precision"],
            "Independent Test": TEST["average_precision"]
        }
    })

    st.subheader("ROC-AUC Comparison")

    st.bar_chart({
        "ROC-AUC": {
            "Validation": VALIDATION["roc_auc"],
            "Independent Test": TEST["roc_auc"]
        }
    })

    st.subheader("Recall Comparison")

    st.bar_chart({
        "Recall": {
            "Validation": VALIDATION["recall"],
            "Independent Test": TEST["recall"]
        }
    })

    st.info(
        "The validation recall target was 80%. "
        "Independent test recall was 75.68%, so the "
        "illustrative target was not met. No test-driven "
        "threshold adjustment was made."
    )

# ==========================================
# MODEL CARD
# ==========================================

elif page == "Model Card":

    st.header("Model Card")

    st.subheader("Model Information")

    st.write("**Project:** Credit Card Fraud Detection")

    st.write("**Model:** Histogram Gradient Boosting")

    st.write("**Version:** 1.0.0")

    st.write("**Task:** Binary Classification")

    st.write("**Positive class:** Historical fraud label")

    st.divider()

    st.subheader("Dataset Information")

    st.write(
        "Source: Worldline and Université Libre de Bruxelles."
    )

    st.write(
        "The dataset is an anonymized historical benchmark "
        "with PCA-transformed features and transaction amount."
    )

    st.write(
        "The original source contains 284,807 records, "
        "including 492 fraud labels."
    )

    st.markdown(
        "[Original dataset attribution and source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)"
    )

    st.divider()

    st.subheader("Intended Use")

    st.write(
        "Educational research, portfolio demonstration, "
        "historical model evaluation and discussion of "
        "imbalanced classification."
    )

    st.subheader("Out-of-Scope Use")

    st.write(
        "- Live payment approval or denial.\n"
        "- Automated transaction blocking.\n"
        "- Real customer risk assessment.\n"
        "- Financial or regulatory decisions."
    )

    st.subheader("Limitations")

    limitations = [
        "Historical anonymized data only.",
        "No prospective or external-market validation.",
        "Highly imbalanced target classes.",
        "Opaque PCA-transformed predictors.",
        "57 false alerts on the independent test.",
        "18 missed fraud labels on the independent test.",
        "No operational fairness validation.",
        "No production monitoring or regulatory approval."
    ]

    for item in limitations:
        st.write(f"- {item}")

    st.divider()

    st.subheader("Publication and Privacy")

    st.success(
        "This public dashboard contains aggregate historical "
        "evaluation results only. It does not host the original "
        "dataset, trained model or transaction-level records."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
### Credit Card Fraud Detection

**Data Science Portfolio — Project 16 of 25**

Developed by Sanketh KS

[GitHub Project Repository](https://github.com/sankethks27/credit-card-fraud-detection)

[Dataset Attribution](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

Educational research demonstration only.

No live transaction scoring, payment decisions or fraud prevention.
""")

# ==========================================
# DOWNLOAD AGGREGATE METRICS
# ==========================================

csv_buffer = io.StringIO()

writer = csv.writer(csv_buffer)

writer.writerow([
    "Metric",
    "Validation",
    "Independent Test"
])

for metric in comparison_metrics:
    writer.writerow([
        metric,
        VALIDATION[metric],
        TEST[metric]
    ])

st.download_button(
    label="Download Aggregate Metrics CSV",
    data=csv_buffer.getvalue(),
    file_name="fraud_detection_aggregate_metrics.csv",
    mime="text/csv"
)
