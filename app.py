
import os
import streamlit as st
import pandas as pd
import joblib

from io import BytesIO

from modules.visualization import create_model_comparison_chart
from modules.data_analysis import analyze_dataset
from modules.preprocessing import clean_dataset
from modules.model_training import train_models, select_best_model
from modules.evaluation import evaluate_model
from modules.report_generator import generate_pdf_report


# PAGE CONFIGURATION

st.set_page_config(
    page_title="Automated Predictive Machine Learning System",
    layout="wide"
)


# PURPLE GRADIENT THEME

st.markdown("""
<style>

/* Main background */

.stApp {
    background: linear-gradient(
        135deg,
        #1E1B4B 0%,
        #4C1D95 50%,
        #312E81 100%
    );
    color: #FFFFFF;
}

/* Main headings */

h1, h2, h3, h4, h5, h6 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Normal text */

.stMarkdown p,
.stMarkdown li,
.stCaption,
.stText,
.stApp label {
    color: #EDE9FE !important;
}

/* Main title */

h1 {
    letter-spacing: 0.5px;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        90deg,
        #A78BFA,
        #C084FC
    ) !important;

    color: #1E1B4B !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 22px !important;
    font-weight: 700 !important;
    transition: 0.3s ease;
}

/* Button text */

.stButton > button p,
.stFormSubmitButton > button p,
.stDownloadButton > button p {
    color: #1E1B4B !important;
    font-weight: 700 !important;
}

/* Button hover */

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: #DDD6FE !important;
    color: #1E1B4B !important;
    border: 1px solid #C4B5FD !important;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: rgba(167, 139, 250, 0.15);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #A78BFA;
}

/* Input fields */

.stTextInput input,
.stNumberInput input {
    background-color: #F5F3FF !important;
    color: #1E1B4B !important;
    border-radius: 8px;
}

/* Select boxes */

[data-baseweb="select"] > div {
    background-color: #F5F3FF !important;
    color: #1E1B4B !important;
    border-radius: 8px;
}

/* Metrics */

[data-testid="stMetric"] {
    background: rgba(167, 139, 250, 0.15);
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #8B5CF6;
}

/* Metric values */

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    border: 1px solid #A78BFA;
    border-radius: 10px;
}

/* Dividers */

hr {
    border-color: #A78BFA !important;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Forms */

[data-testid="stForm"] {
    background: rgba(167, 139, 250, 0.10);
    padding: 20px;
    border: 1px solid #8B5CF6;
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)


# CREATE MODELS FOLDER IF NEEDED

os.makedirs("models", exist_ok=True)


# SESSION STATE

if "best_model" not in st.session_state:
    st.session_state.best_model = None

if st.session_state.best_model is None:
    try:
        st.session_state.best_model = joblib.load(
            "models/best_model.joblib"
        )
    except FileNotFoundError:
        pass


# MAIN TITLE

st.title("Automated Predictive Machine Learning System")

st.caption(
    "An intelligent platform for automated data analysis, "
    "preprocessing, model training and prediction."
)

st.divider()

st.write(
    "Upload a dataset to analyze, clean, train and evaluate "
    "machine learning models."
)


# DATASET UPLOAD

uploaded_file = st.file_uploader(
    "Upload CSV Dataset",
    type=["csv"]
)


if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)


    # DATASET PREVIEW

    st.subheader("Dataset Preview")

    st.dataframe(df.head(), use_container_width=True)


    # DATASET INFORMATION

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])

    col2.metric("Columns", df.shape[1])

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )


    # DATASET ANALYSIS

    analysis = analyze_dataset(df)

    st.subheader("Dataset Analysis")

    st.write("Numeric Columns:", analysis["numeric_columns"])

    st.write(
        "Categorical Columns:",
        analysis["categorical_columns"]
    )

    st.write(
        "Duplicate Rows:",
        analysis["duplicate_rows"]
    )

    st.write(
        "Missing Values:",
        analysis["missing_values"]
    )

    st.write(
        "Data Types:",
        analysis["data_types"]
    )


    # DATA PREPROCESSING

    st.subheader("Data Preprocessing")

    cleaned_df = clean_dataset(df)

    st.success("Dataset preprocessing completed!")

    st.dataframe(
        cleaned_df.head(),
        use_container_width=True
    )


    # MACHINE LEARNING

    st.subheader("Machine Learning")

    target = st.selectbox(
        "Select the target column",
        cleaned_df.columns
    )

    task = st.selectbox(
        "Select prediction type",
        ["classification", "regression"]
    )


    # MODEL TRAINING

    if st.button("Train Machine Learning Models"):

        try:

            X = cleaned_df.drop(columns=[target])

            y = cleaned_df[target]

            if X.empty:

                st.error(
                    "Dataset must contain input columns."
                )

            elif y.nunique() < 2:

                st.error(
                    "Target column must contain at least two values."
                )

            elif (
                task == "regression"
                and not pd.api.types.is_numeric_dtype(y)
            ):

                st.error(
                    "Regression requires a numeric target column."
                )

            else:

                with st.spinner("Training models..."):

                    results = train_models(X, y, task)

                    best_name, best_model = select_best_model(
                        results,
                        task
                    )

                    st.session_state.best_model = best_model

                    st.session_state.feature_columns = (
                        X.columns.tolist()
                    )

                    joblib.dump(
                        best_model,
                        "models/best_model.joblib"
                    )


                st.success("Model training completed!")


                # MODEL COMPARISON

                st.subheader("Model Comparison")

                comparison = pd.DataFrame({

                    "Model": list(results.keys()),

                    "Validation Score": [
                        results[name]["score"]
                        for name in results
                    ],

                    "Test Score": [
                        results[name]["test_score"]
                        for name in results
                    ]

                })

                st.dataframe(
                    comparison,
                    use_container_width=True
                )


                # VISUAL MODEL COMPARISON

                st.subheader("Visual Model Comparison")

                fig = create_model_comparison_chart(results)

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


                # BEST MODEL

                st.subheader("Best Model")

                st.write(best_name)

                best_result = results[best_name]


                # MODEL EVALUATION

                metrics = evaluate_model(
                    best_result["actual"],
                    best_result["predictions"],
                    task
                )

                st.subheader("Model Evaluation")

                st.write(metrics)


                # PDF REPORT

                st.subheader("Download PDF Report")

                pdf_report = generate_pdf_report(
                    analysis,
                    metrics,
                    best_name
                )

                st.download_button(
                    label="Download PDF Report",
                    data=pdf_report,
                    file_name="ML_System_Report.pdf",
                    mime="application/pdf"
                )


        except Exception as error:

            st.error(f"An error occurred: {error}")


    # DYNAMIC PREDICTION SECTION

    if st.session_state.best_model is not None:

        st.subheader("Dynamic Prediction")

        feature_columns = list(
            st.session_state.best_model.feature_names_in_
        )

        if all(
            column in cleaned_df.columns
            for column in feature_columns
        ):

            with st.form("dynamic_prediction_form"):

                input_data = {}

                for column in feature_columns:

                    if pd.api.types.is_numeric_dtype(
                        cleaned_df[column]
                    ):

                        default_value = float(
                            cleaned_df[column].median()
                        )

                        input_data[column] = st.number_input(
                            f"Enter {column}",
                            value=default_value,
                            key=f"prediction_{column}"
                        )

                    else:

                        options = (
                            cleaned_df[column]
                            .dropna()
                            .unique()
                            .tolist()
                        )

                        if options:

                            input_data[column] = st.selectbox(
                                f"Select {column}",
                                options,
                                key=f"prediction_{column}"
                            )


                predict_button = st.form_submit_button(
                    "Predict Result"
                )


            # PREDICTION

            if predict_button:

                new_data = pd.DataFrame([input_data])

                try:

                    prediction = (
                        st.session_state.best_model.predict(
                            new_data
                        )
                    )

                    st.success(
                        f"Predicted Result: {prediction[0]}"
                    )

                    prediction_results = new_data.copy()

                    prediction_results["Prediction"] = prediction

                    st.download_button(
                        "Download Prediction Results",
                        data=prediction_results.to_csv(
                            index=False
                        ),
                        file_name="prediction_results.csv",
                        mime="text/csv"
                    )


                except Exception as error:

                    st.error(
                        f"Prediction error: {error}"
                    )


        else:

            st.warning(
                "The uploaded dataset columns do not match "
                "the saved model. Train a model for this dataset first."
            )


else:

    st.info("Upload a CSV file to begin.")
