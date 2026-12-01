
import streamlit as st
import joblib
import os
from datetime import datetime

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="AI SMS Spam Detector",
    page_icon="📩",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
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

    .result-card h2 {
        color: white;
    }

    .small-note {
        color: #9ca3af;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
MODEL_PATH = "models/spam_classifier.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Please run python src/train_model.py first.")
    st.stop()

model = load_model()


# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""


def set_example(message):
    st.session_state.sms_input = message


# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>📩 AI SMS Spam Detector</h1>
    <p>Intelligent SMS classification powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD METRICS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🤖 AI Model", "Naive Bayes")

with col2:
    st.metric("📊 Test Accuracy", "96.71%")

with col3:
    st.metric("🧠 Text Processing", "TF-IDF")


st.divider()


# ---------------- MAIN INPUT SECTION ----------------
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
        use_container_width=True,
        on_click=set_example,
        args=("Congratulations! You won a free prize. Call now to claim your reward!",)
    )

    st.button(
        "🎁 Promotional SMS Example",
        use_container_width=True,
        on_click=set_example,
        args=("URGENT! You have won a cash prize. Claim your free reward now!",)
    )


# ---------------- PREDICTION ----------------
if check_button:

    if not message.strip():
        st.warning("Please enter an SMS message first.")

    else:
        prediction = model.predict([message])[0]

        probabilities = model.predict_proba([message])[0]
        class_index = list(model.classes_).index(prediction)
        confidence = probabilities[class_index] * 100

        if prediction == "spam":
            st.markdown(f"""
            <div class="result-card spam">
                <h2>🚨 SPAM MESSAGE DETECTED</h2>
                <h3>Confidence: {confidence:.2f}%</h3>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-card ham">
                <h2>✅ NORMAL MESSAGE (HAM)</h2>
                <h3>Confidence: {confidence:.2f}%</h3>
            </div>
            """, unsafe_allow_html=True)

        st.progress(float(confidence / 100))

        st.caption(
            "Confidence is the model's estimated probability for its predicted class, "
            "not a guarantee of correctness."
        )

        # Save prediction in history
        st.session_state.history.insert(0, {
            "message": message,
            "prediction": prediction.upper(),
            "confidence": f"{confidence:.2f}%",
            "time": datetime.now().strftime("%H:%M:%S")
        })


# ---------------- PREDICTION HISTORY ----------------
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

else:
    st.info("No predictions yet. Analyze an SMS to see your history here.")


# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p><b>AI SMS Spam Detector</b></p>
    <p class="small-note">
        Developed using Python, Streamlit, TF-IDF and Multinomial Naive Bayes.
    </p>
    <p class="small-note">
        Academic AI/ML project | Model predictions may contain errors.
    </p>
</div>
""", unsafe_allow_html=True)
