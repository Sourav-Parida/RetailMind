"""Streamlit interface for local churn prediction and model comparison."""

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.churn.config import MODEL_DIR, PREDICTION_CSV
from src.churn.data import load_customer_csv
from src.churn.model_codes import saved_metadata
from src.churn.predict import best_model_name, predict, predict_batch

YES_NO = ("No", "Yes")
INTERNET_FEATURES = (
    ("OnlineSecurity", "Online security"),
    ("OnlineBackup", "Online backup"),
    ("DeviceProtection", "Device protection"),
    ("TechSupport", "Tech support"),
    ("StreamingTV", "Streaming TV"),
    ("StreamingMovies", "Streaming movies"),
)
METRIC_LABELS = {
    "cv_recall": "CV recall",
    "accuracy": "Test accuracy",
    "precision": "Test precision",
    "recall": "Test recall",
    "f1": "Test F1",
    "roc_auc": "Test ROC-AUC",
}


def customer_form() -> tuple[dict[str, Any], bool]:
    """Collect the raw Telco features expected by the saved preprocessor."""
    with st.form("customer"):
        customer: dict[str, Any] = {}
        account, services, billing = st.columns(3)
        with account:
            st.subheader("Customer")
            customer["tenure"] = st.number_input("Tenure (months)", min_value=0, value=1)
            customer["gender"] = st.selectbox("Gender", ("Female", "Male"))
            customer["SeniorCitizen"] = int(st.checkbox("Senior citizen"))
            customer["Partner"] = st.selectbox("Partner", YES_NO)
            customer["Dependents"] = st.selectbox("Dependents", YES_NO)
            customer["PhoneService"] = st.selectbox("Phone service", ("Yes", "No"))
            customer["MultipleLines"] = st.selectbox(
                "Multiple lines", (*YES_NO, "No phone service"),
            )

        with services:
            st.subheader("Internet")
            customer["InternetService"] = st.selectbox("Internet service", ("DSL", "Fiber optic", "No"))
            for key, label in INTERNET_FEATURES:
                customer[key] = st.selectbox(label, (*YES_NO, "No internet service"))

        with billing:
            st.subheader("Billing")
            customer["Contract"] = st.selectbox("Contract", ("Month-to-month", "One year", "Two year"))
            customer["PaperlessBilling"] = st.selectbox("Paperless billing", ("Yes", "No"))
            customer["PaymentMethod"] = st.selectbox(
                "Payment method",
                ("Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"),
            )
            customer["MonthlyCharges"] = st.number_input("Monthly charges", min_value=0.0, value=30.0)
            total = st.number_input("Total charges", min_value=0.0, value=30.0)
            customer["TotalCharges"] = None if st.checkbox("Total charges unavailable") else total

        submitted = st.form_submit_button("Predict churn", type="primary")

    if customer["PhoneService"] == "No":
        customer["MultipleLines"] = "No phone service"
    elif customer["MultipleLines"] == "No phone service":
        customer["MultipleLines"] = "No"

    if customer["InternetService"] == "No":
        customer.update(dict.fromkeys((key for key, _ in INTERNET_FEATURES), "No internet service"))
    else:
        for key, _ in INTERNET_FEATURES:
            if customer[key] == "No internet service":
                customer[key] = "No"
    return customer, submitted


def model_label(name: str) -> str:
    day, description = name.split("_", 1)
    description = description.replace("_", " ").title().replace("Svm", "SVM").replace("Ann", "ANN")
    return f"Day {day[1:]} - {description}"


def render_comparison(metadata: dict, default_model: str) -> None:
    """Display held-out metrics and the CV recall used for selection."""
    rows = [
        {"Model": model_label(name), **info["metrics"]}
        for name, info in metadata.items()
    ]
    comparison = (
        pd.DataFrame(rows)
        .set_index("Model")
        .reindex(columns=list(METRIC_LABELS))
        .rename(columns=METRIC_LABELS)
    )
    scores = comparison.rename(
        columns={"Test accuracy": "Accuracy", "Test precision": "Precision",
                "Test recall": "Recall", "Test F1": "F1 Score", "Test ROC-AUC": "ROC-AUC"},
    )
    scores = scores[["CV recall","Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC",]]
    metrics = list(scores.columns)
    st.subheader("Complete Model Comparison")
    st.dataframe(
        scores.reset_index().style.format("{:.2%}", subset=metrics, na_rep="—")
        .highlight_max(subset=metrics, props="background-color: #a6e8aa; color: #163923"),
        hide_index=True,
        use_container_width=True,
        height=36 + 35 * len(scores),
    )

    metric = st.selectbox("Select evaluation metric", metrics)
    st.subheader(f"{metric} Comparison")
    ranked = scores[metric].dropna().rename("Score").reset_index()
    if ranked.empty:
        st.info("No saved scores for this metric.")
    else:
        base = alt.Chart(ranked).encode(
            x=alt.X("Score:Q", title=metric, scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format=".0%")),
            y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        )
        bars = base.mark_bar().encode(
            color=alt.Color(
                "Score:Q", scale=alt.Scale(type="quantile", range=["#dbeaf6", "#88bbdf", "#3586bd", "#10376c"]),
                legend=None,
            ),
            tooltip=["Model:N", alt.Tooltip("Score:Q", title=metric, format=".2%")],
        )
        labels = base.mark_text(align="left", dx=5).encode(text=alt.Text("Score:Q", format=".2%"))
        st.altair_chart((bars + labels).properties(height=max(180, 32 * len(ranked))), use_container_width=True)

    st.subheader("Overall Performance Comparison")
    overall = scores.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score").dropna()
    chart = alt.Chart(overall).mark_bar().encode(
        x=alt.X(
            "Model:N",
            title=None,
            sort=list(scores.index),
            axis=alt.Axis(labelAngle=-55, labelOverlap=False, labelLimit=360),
        ),
        xOffset=alt.XOffset("Metric:N", sort=metrics),
        y=alt.Y("Score:Q", title="Score (%)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color(
            "Metric:N", sort=metrics,
            scale=alt.Scale(
                domain=metrics,
                range=["#0875c1", "#0875c1", "#d83a49", "#ed9b5c", "#229b88", "#d83a49"],
            ),
        ),
        opacity=alt.condition(
            alt.FieldOneOfPredicate(field="Metric", oneOf=["Precision", "CV recall"]),
            alt.value(0.48),
            alt.value(1),
        ),
        tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".2%")],
    ).properties(height=310)
    st.altair_chart(chart, use_container_width=True)

    st.divider()
    st.subheader("🏆 Production Champion")
    champion = model_label(default_model)
    st.write(f"**{champion}**")
    for label in ("Test recall", "CV recall", "Test accuracy", "Test F1", "Test ROC-AUC"):
        score = comparison.at[champion, label]
        value = f"{score:.2%}" if pd.notna(score) else "Not recorded"
        st.markdown(f"- {label}: {value}")
    st.write("The default model is selected by cross-validation recall. Recall measures how many actual churners the model identifies.")
    st.caption("Scores come from saved training results, not from the model selected for prediction.")

    if comparison["CV recall"].isna().any():
        st.caption("Models without a CV recall score are not eligible for selection. Retrain them to add scores.")


def render_batch_prediction(model: str) -> None:
    """Score an uploaded CSV or the same saved CSV used by the terminal menu."""
    source = st.radio(
        "CSV source", ["Upload your own CSV", f"Use saved {PREDICTION_CSV.name}"], horizontal=True,
    )
    if source == "Upload your own CSV":
        csv_file = st.file_uploader(
            "Upload customer CSV", type=["csv"],
            help="Use the same feature column headers as the Telco dataset. customerID and Churn are optional.",
        )
    else:
        csv_file = PREDICTION_CSV
    if not st.button("Predict churn from CSV", type="primary", disabled=csv_file is None):
        return

    try:
        customers = load_customer_csv(csv_file)
        results = predict_batch(customers, model)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not predict from this CSV: {error}")
        return

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True,
        column_config={
            "churn_probability": st.column_config.NumberColumn("Churn probability", format="percent"),
            "prediction": "Predicted churn",
            "model_used": "Model",
        },
    )
    st.download_button(
        "Download predictions", results.to_csv(index=False), "churn_predictions.csv", "text/csv",
        on_click="ignore",
    )


def main() -> None:
    """Run the local Streamlit workflow without an API service."""
    st.set_page_config(page_title="Churn Platform", layout="wide")
    st.title("Customer churn")
    try:
        default_model = best_model_name()
        metadata = saved_metadata(MODEL_DIR)
        if default_model not in metadata:
            raise ValueError(f"Default model {default_model!r} has no saved metadata.")
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Could not load the model artifacts: {error}")
        return

    models = list(metadata)
    model = st.sidebar.selectbox(
        "Model", models, index=models.index(default_model),
    )
    predict_tab, comparison_tab = st.tabs(["Predict", "Model comparison"])

    with predict_tab:
        mode = st.radio("Prediction input", ["Single customer", "Upload CSV"], horizontal=True)
        if mode == "Upload CSV":
            render_batch_prediction(model)
        else:
            customer, submitted = customer_form()
            if submitted:
                try:
                    result = predict(customer, model).iloc[0]
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(str(error))
                else:
                    probability, label = st.columns(2)
                    probability.metric("Churn probability", f"{result['churn_probability']:.1%}")
                    label.metric("Predicted churn", result["prediction"])

    with comparison_tab:
        render_comparison(metadata, default_model)


if __name__ == "__main__":
    main()
