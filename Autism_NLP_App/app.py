import streamlit as st
import pandas as pd
import time
from datetime import datetime
from nlp_modules.classical import classical_nlp
from models.statistical_model import statistical_nlp
from nlp_modules.hybrid import hybrid_nlp
from sklearn.metrics import precision_score, recall_score, f1_score

st.set_page_config(page_title="Autism Communication Monitoring System", page_icon="🧠", layout="wide")

# Simple CSS
st.markdown("""
<style>
    .main-header {color: #1f77b4; font-size: 2em; font-weight: bold;}
    .sub-header {color: #ff7f0e; font-size: 1.5em;}
    .sidebar {background-color: #f0f8ff; padding: 10px; border-radius: 10px;}
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown('<div class="sidebar">', unsafe_allow_html=True)
    st.header("🧠 Quick Info")
    st.write("**Module 34**: Robustness to unseen autism speech patterns.")
    st.write("**Outcomes**: Improved accuracy, early insights, therapist support.")
    st.write("**Models**: Classical (rules), Statistical (ML), Hybrid (combined).")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<h1 class="main-header">Autism Communication Monitoring System 🧠</h1>', unsafe_allow_html=True)
st.write("Real-Time NLP-Based Behavioral Support Tool – Enhanced with History & Color Feedback!")

# Load dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/autism_data_500.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Run `generate_dataset.py`.")
        return pd.DataFrame()

df = load_data()
if df.empty:
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

def evaluate(model_func):
    with st.spinner("Evaluating..."):
        y_true = []
        y_pred = []
        start = time.time()

        for i in range(len(df)):
            text = df["text"][i]
            true_label = df["label"][i]
            pred_label = model_func(text)
            y_true.append(true_label)
            y_pred.append(pred_label)

        end = time.time()

        precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        response_time = (end - start) / len(df)

        return precision, recall, f1, response_time

tab1, tab2, tab3 = st.tabs(["🔍 Predictions", "📊 Metrics", "📜 History"])

with tab1:
    st.markdown('<h2 class="sub-header">Enter Autism Patient Message</h2>', unsafe_allow_html=True)
    
    # Text Input
    user_text = st.text_input("Type a message:", placeholder="e.g., I feel sad")
    if st.button("Add Message (Text)"):
        if user_text:
            classical_pred = classical_nlp(user_text)
            statistical_pred = statistical_nlp(user_text)
            hybrid_pred = hybrid_nlp(user_text)
            
            predictions = [classical_pred, statistical_pred, hybrid_pred]
            if len(set(predictions)) == 1:
                if predictions[0] == "neutral":
                    st.warning(f"🟡 Neutral – All agree on: **{predictions[0]}**")
                else:
                    st.success(f"✅ Good Match! All agree on: **{predictions[0]}**")
            elif "neutral" in predictions:
                st.warning(f"🟡 Neutral Detected – Mixed. Classical: {classical_pred}, Statistical: {statistical_pred}, Hybrid: {hybrid_pred}")
            else:
                st.error(f"❌ Conflicting – Review. Classical: {classical_pred}, Statistical: {statistical_pred}, Hybrid: {hybrid_pred}")
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.history.append({
                "Timestamp": timestamp,
                "Input": user_text,
                "Classical": classical_pred,
                "Statistical": statistical_pred,
                "Hybrid": hybrid_pred,
                "Agreement": "Yes" if len(set(predictions)) == 1 else "No"
            })
    
    # Voice Input
    if st.button("🎤 Add Message (Voice)"):
        try:
            import speech_recognition as sr
            import pyttsx3
            engine = pyttsx3.init()
            recognizer = sr.Recognizer()
            
            with sr.Microphone() as source:
                st.info("Listening... Speak clearly (e.g., 'I feel sad').")
                audio = recognizer.listen(source, timeout=5)
                voice_text = recognizer.recognize_google(audio)
                
                if voice_text:
                    st.success(f"Heard: '{voice_text}'")
                    
                    classical_pred = classical_nlp(voice_text)
                    statistical_pred = statistical_nlp(voice_text)
                    hybrid_pred = hybrid_nlp(voice_text)
                    
                    predictions = [classical_pred, statistical_pred, hybrid_pred]
                    if len(set(predictions)) == 1:
                        if predictions[0] == "neutral":
                            st.warning(f"🟡 Neutral – All agree on: **{predictions[0]}**")
                        else:
                            st.success(f"✅ Good Match! All agree on: **{predictions[0]}**")
                    elif "neutral" in predictions:
                        st.warning(f"🟡 Neutral Detected – Mixed. Classical: {classical_pred}, Statistical: {statistical_pred}, Hybrid: {hybrid_pred}")
                    else:
                        st.error(f"❌ Conflicting – Review. Classical: {classical_pred}, Statistical: {statistical_pred}, Hybrid: {hybrid_pred}")
                    
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.history.append({
                        "Timestamp": timestamp,
                        "Input": voice_text,
                        "Classical": classical_pred,
                        "Statistical": statistical_pred,
                        "Hybrid": hybrid_pred,
                        "Agreement": "Yes" if len(set(predictions)) == 1 else "No"
                    })
                    
                    engine.say(f"Prediction: {hybrid_pred}")
                    engine.runAndWait()
                else:
                    st.error("No speech detected.")
        except sr.WaitTimeoutError:
            st.error("Timeout: No speech detected.")
        except sr.UnknownValueError:
            st.error("Could not understand speech.")
        except sr.RequestError:
            st.error("Speech service error.")
        except ImportError:
            st.error("Voice libraries not installed.")
        except Exception as e:
            st.error(f"Voice error: {e}")
    
    # Display Latest Predictions
    if st.session_state.history:
        last_entry = st.session_state.history[-1]
        st.subheader("📋 Latest Predictions")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write("**Classical** (Rules)")
            st.write(f"Prediction: {last_entry['Classical']}")
        with col2:
            st.write("**Statistical** (ML)")
            st.write(f"Prediction: {last_entry['Statistical']}")
        with col3:
            st.write("**Hybrid** (Combined)")
            st.write(f"Prediction: {last_entry['Hybrid']}")

with tab2:
    st.markdown('<h2 class="sub-header">System Evaluation Metrics</h2>', unsafe_allow_html=True)
    st.write("Comparing robustness.")

    c = evaluate(classical_nlp)
    s = evaluate(statistical_nlp)
    h = evaluate(hybrid_nlp)

    results = pd.DataFrame({
        "Model": ["Classical", "Statistical", "Hybrid"],
        "Precision": [round(c[0], 4), round(s[0], 4), round(h[0], 4)],
        "Recall": [round(c[1], 4), round(s[1], 4), round(h[1], 4)],
        "F1-Score": [round(c[2], 4), round(s[2], 4), round(h[2], 4)],
        "Response Time (s)": [round(c[3], 4), round(s[3], 4), round(h[3], 4)]
    })

    best_f1_idx = results["F1-Score"].idxmax()
    st.table(results.style.apply(lambda x: ['background-color: lightgreen' if i == best_f1_idx else '' for i in range(len(x))], axis=0, subset=["F1-Score"]))

    st.subheader("🎯 F1-Score Comparison")
    st.progress(results.loc[0, "F1-Score"])
    st.progress(results.loc[1, "F1-Score"])
    st.progress(results.loc[2, "F1-Score"])
    st.caption("Green bar: Most robust model.")

with tab3:
    st.markdown('<h2 class="sub-header">Prediction History Logs</h2>', unsafe_allow_html=True)
    st.write("Track past inputs.")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        st.table(history_df)
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.success("History cleared!")
    else:
        st.info("No history yet.")

st.markdown("---")
st.subheader("💡 Interpretability & Therapist Support")
st.write("""
- **Classical**: Rule-based, fast, interpretable.
- **Statistical**: ML, robust to unseen patterns.
- **Hybrid**: Best of both.
This supports early behavioral insights.
""")
st.write("**Capstone Note**: Statistical model shows highest robustness.")