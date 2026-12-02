import pandas as pd
import streamlit as st
import joblib

from pathlib import Path
from datetime import datetime
from sklearn.metrics import precision_recall_fscore_support

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI SMS Spam Detector",
    page_icon="📩",
    layout="wide"
)

# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"
REPORT_PATH = BASE_DIR / "reports" / "all_predictions.csv"

# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>
        .main {
            background-color: #0e1117;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1100px;
        }

        .hero {
            padding: 28px;
            border-radius: 18px;
            background: linear-gradient(120deg, #172554, #312e81);
            text-align: center;
            margin-bottom: 25px;
        }

        .hero h1 {
            color: white;
            font-size: 38px;
            margin-bottom: 8px;
        }

        .hero p {
            color: #dbeafe;
            font-size: 16px;
        }

        .result-card {
            padding: 22px;
            border-radius: 14px;
            margin-top: 20px;
            text-align: center;
        }

        .spam {
            background-color: #451a24;
            border: 1px solid #ef4444;
        }

        .ham {
            background-color: #12372a;
            border: 1px solid #22c55e;
        }

        .result-card h2,
        .result-card h3 {
            color: white;
        }

        .small-note {
            color: #9ca3af;
            font-size: 13px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# =====================================================
# 4. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model(model_path):
    """Load the trained machine-learning model."""
    return joblib.load(model_path)


if not MODEL_PATH.is_file():
    st.error("Trained model not found.")
    st.write(f"Expected model location: {MODEL_PATH}")
    st.info("Run this command from your project folder: python src/train_model.py")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as error:
    st.error("Unable to load the trained model.")
    st.caption(f"Technical details: {error}")
    st.info("Check the model file and your installed Python packages.")
    st.stop()

# =====================================================
# 5. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""


def set_example(message):
    """Put a sample message into the SMS text box."""
    st.session_state.sms_input = message


# =====================================================
# 6. HEADER
# =====================================================

st.markdown(
    """
    <div class="hero">
        <h1>📩 AI SMS Spam Detector</h1>
        <p>Intelligent SMS classification powered by Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True
)

# =====================================================
# 7. DASHBOARD METRICS
# =====================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🤖 AI Model", "Naive Bayes")

with col2:
    st.metric("📊 Test Accuracy", "96.71%")

with col3:
    st.metric("🧠 Text Processing", "TF-IDF")

st.divider()

# =====================================================
# 8. MAIN INPUT SECTION
# =====================================================

left, right = st.columns([2, 1])

with left:
    st.subheader("🔍 Analyze Your SMS")
    st.write("Enter a message below to check whether it is Spam or Ham.")

    message = st.text_area(
        "SMS Message",
        key="sms_input",
        height=170,
        placeholder="Type or paste your SMS message here..."
    )

    check_button = st.button(
        "🔍 Analyze Message",
        use_container_width=True,
        type="primary"
    )

with right:
    st.subheader("💡 Try Examples")
    st.write("Click an example to load it into the message box.")

    st.button(
        "📩 Normal SMS Example",
        use_container_width=True,
        on_click=set_example,
        args=("Hey, are you coming to university tomorrow?",)
    )

    st.button(
        "🚨 Spam SMS Example",
        on_click=set_example,
        args=("Congratulations! You won a free prize. Call now to claim your reward!",),
        use_container_width=True
    )

    st.button(
        "🎁 Promotional SMS Example",
        on_click=set_example,
        args=("URGENT! You have won a cash prize. Claim your free reward now!",),
        use_container_width=True
    )

# =====================================================
# 9. INTELLIGENT PREDICTION SYSTEM
# =====================================================

if check_button:
    if not message or not message.strip():
        st.warning("Please enter an SMS message first.")

    elif len(message.strip()) < 3:
        st.warning("Message is too short. Please enter a meaningful SMS.")

    elif len(message) > 5000:
        st.warning("Message is too long. Maximum allowed length is 5000 characters.")

    else:
        try:
            with st.spinner("Analyzing your message..."):
                prediction = str(model.predict([message])[0]).lower()

                if not hasattr(model, "predict_proba"):
                    raise AttributeError("The loaded model does not support probability estimates.")

                probabilities = model.predict_proba([message])[0]
                classes = [str(label).lower() for label in model.classes_]

                if prediction not in classes:
                    raise ValueError("The model returned an unexpected class.")

                class_index = classes.index(prediction)
                confidence = float(probabilities[class_index] * 100)

                if prediction not in {"spam", "ham"}:
                    raise ValueError("The model returned an unknown class.")

                if not 0 <= confidence <= 100:
                    raise ValueError("The model returned an invalid confidence score.")

            if prediction == "spam":
                st.markdown(
                    f"""
                    <div class="result-card spam">
                        <h2>🚨 SPAM MESSAGE DETECTED</h2>
                        <h3>Confidence: {confidence:.2f}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-card ham">
                        <h2>✅ NORMAL MESSAGE (HAM)</h2>
                        <h3>Confidence: {confidence:.2f}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.progress(confidence / 100)

            st.subheader("🧠 Intelligent Decision Assessment")

            if confidence >= 80:
                st.success("High confidence: The model has a strong prediction.")
            elif confidence >= 60:
                st.warning("Medium confidence: Review this message carefully.")
            else:
                st.error(
                    "Low confidence: The prediction is uncertain. "
                    "Manual review is recommended."
                )

            st.caption(
                "Confidence is the model's estimated probability for its "
                "predicted class, not a guarantee of correctness."
            )

            # Save successful prediction in session history.
            st.session_state.history.insert(
                0,
                {
                    "message": message,
                    "prediction": prediction.upper(),
                    "confidence": f"{confidence:.2f}%",
                    "time": datetime.now().strftime("%H:%M:%S")
                }
            )

        except Exception as error:
            st.error(
                "An unexpected error occurred while analyzing this message. "
                "Please try again."
            )
            st.caption(f"Technical details: {error}")

# =====================================================
# 10. PREDICTION HISTORY
# =====================================================

st.divider()
st.subheader("📋 Prediction History")

if st.session_state.history:
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

    for item in st.session_state.history:
        with st.expander(
            f"{item['prediction']} | {item['confidence']} | {item['time']}"
        ):
            st.write("**Message:**", item["message"])
            st.write("**Prediction:**", item["prediction"])
            st.write("**Confidence:**", item["confidence"])
            st.write("**Time:**", item["time"])
else:
    st.info("No predictions yet. Analyze an SMS to see your history here.")

# =====================================================
# 11. MODEL EVALUATION DASHBOARD
# =====================================================

st.divider()
st.header("📊 Model Evaluation Dashboard")

if REPORT_PATH.is_file():
    try:
        evaluation_data = pd.read_csv(REPORT_PATH)

        required_columns = {
            "message",
            "actual_label",
            "predicted_label",
            "confidence"
        }

        if not required_columns.issubset(evaluation_data.columns):
            st.error(
                "The evaluation file is missing required columns: "
                "message, actual_label, predicted_label, confidence."
            )
        elif evaluation_data.empty:
            st.warning("The evaluation file contains no prediction records.")
        else:
            # Normalize labels to avoid case-related mismatches.
            evaluation_data["actual_label"] = (
                evaluation_data["actual_label"].astype(str).str.lower()
            )
            evaluation_data["predicted_label"] = (
                evaluation_data["predicted_label"].astype(str).str.lower()
            )

            total = len(evaluation_data)
            correct = (
                evaluation_data["actual_label"]
                == evaluation_data["predicted_label"]
            ).sum()
            incorrect = total - correct
            accuracy = correct / total * 100

            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Test Accuracy", f"{accuracy:.2f}%")
            metric_col2.metric("Correct Predictions", int(correct))
            metric_col3.metric("Incorrect Predictions", int(incorrect))

            # Confusion matrix table.
            st.subheader("Confusion Matrix")

            confusion = pd.crosstab(
                evaluation_data["actual_label"],
                evaluation_data["predicted_label"]
            ).reindex(
                index=["ham", "spam"],
                columns=["ham", "spam"],
                fill_value=0
            )

            st.dataframe(confusion, use_container_width=True)
            st.caption(
                "Rows represent actual labels. Columns represent predicted labels."
            )

            # Correct vs incorrect predictions.
            st.subheader("Prediction Performance")

            performance_data = pd.DataFrame(
                {"Messages": [int(correct), int(incorrect)]},
                index=["Correct", "Incorrect"]
            )
            st.bar_chart(performance_data)

            # Precision, recall, F1-score and support.
            st.subheader("📈 Precision, Recall and F1-Score")

            precision, recall, f1, support = precision_recall_fscore_support(
                evaluation_data["actual_label"],
                evaluation_data["predicted_label"],
                labels=["ham", "spam"],
                zero_division=0
            )

            metrics_df = pd.DataFrame(
                {
                    "Precision": precision,
                    "Recall": recall,
                    "F1-Score": f1,
                    "Support": support
                },
                index=["HAM", "SPAM"]
            )

            st.dataframe(
                metrics_df.style.format(
                    {
                        "Precision": "{:.2%}",
                        "Recall": "{:.2%}",
                        "F1-Score": "{:.2%}",
                        "Support": "{:.0f}"
                    }
                ),
                use_container_width=True
            )

            st.bar_chart(
                metrics_df[["Precision", "Recall", "F1-Score"]]
            )

            st.caption(
                "Precision measures how often predictions for a class are correct. "
                "Recall measures how many actual messages of that class were found. "
                "F1-score balances precision and recall."
            )

            # Failure-case analysis.
            st.subheader("⚠️ Failure Case Analysis")

            failures = evaluation_data[
                evaluation_data["actual_label"]
                != evaluation_data["predicted_label"]
            ].copy()

            st.write(f"Total incorrect predictions: {len(failures)}")

            if not failures.empty:
                display_columns = [
                    "message",
                    "actual_label",
                    "predicted_label",
                    "confidence"
                ]

                st.dataframe(
                    failures[display_columns].head(10),
                    use_container_width=True
                )

                st.warning(
                    "These examples show where the model made incorrect predictions. "
                    "High confidence does not guarantee that a prediction is correct."
                )
            else:
                st.success("No incorrect predictions found in this evaluation file.")

    except Exception as error:
        st.error("Unable to load or display the evaluation results.")
        st.caption(f"Technical details: {error}")
else:
    st.info(
        "Evaluation results are not available yet. "
        "Run: python src/evaluate_model.py"
    )

# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <p><b>AI SMS Spam Detector</b></p>
        <p class="small-note">
            Developed using Python, Streamlit, TF-IDF and Multinomial Naive Bayes.
        </p>
        <p class="small-note">
            SWYNEX AI/ML Project | Model predictions may contain errors.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
