import os
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# =========================================================
# CYBERSHIELD AI — COMPLETE STREAMLIT APP
# Keep this file beside cyberbullying_tweets.csv, or provide a
# compatible model pipeline in the model/ folder.
# =========================================================
st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
PIPELINE_PATH = os.path.join(MODEL_DIR, "cybershield_pipeline.pkl")
MODEL_PATH = os.path.join(MODEL_DIR, "cybershield_model.pkl")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.pkl")
DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "cyberbullying_tweets.csv"),
    os.path.join(BASE_DIR, "cyberbullying_tweets(1).csv"),
    os.path.join(BASE_DIR, "dataset", "cyberbullying_tweets.csv"),
]
VECTORIZER_CANDIDATES = [
    os.path.join(MODEL_DIR, "vectorizer.pkl"),
    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"),
    os.path.join(BASE_DIR, "vectorizer.pkl"),
]

# -------------------- Styling --------------------
st.markdown("""
<style>
:root {--ink:#35205f;--purple:#7650d9;--lavender:#c8b5ff;}
html,body,.stApp{color:#35205f!important;background:#f8f3ff!important}
.stApp{background-image:radial-gradient(ellipse at 8% 10%,rgba(221,203,255,.8),transparent 35%),radial-gradient(ellipse at 90% 12%,rgba(255,214,246,.75),transparent 32%),radial-gradient(ellipse at 75% 85%,rgba(210,240,255,.7),transparent 35%),linear-gradient(135deg,#f8f2ff,#fff5fc 48%,#f0f5ff)!important;background-attachment:fixed!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"],[data-testid="stMainBlockContainer"],[data-testid="stVerticalBlock"],[data-testid="stHorizontalBlock"],[data-testid="stHeader"]{background:transparent!important}
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1450px}
[data-testid="stSidebar"],[data-testid="stSidebar"]>div:first-child{background:linear-gradient(165deg,#eee5ff,#f9e7fb 55%,#e9f5ff)!important;border-right:1px solid #7650d933}
[data-testid="stSidebar"] *{color:#432b78!important}
h1,h2,h3,h4,p,label,.stMarkdown{color:#432b78}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input{background:#ffffffed!important;border:1px solid #7650d944!important;border-radius:12px!important;color:#35205f!important}
.stButton>button,[data-testid="stDownloadButton"] button{border:1px solid #7650d933!important;border-radius:12px!important;background:linear-gradient(100deg,#7650e8,#bb83f0 58%,#f0a9dc)!important;color:white!important;font-weight:750!important;transition:transform .2s,box-shadow .2s}
.stButton>button:hover,[data-testid="stDownloadButton"] button:hover{transform:translateY(-2px);box-shadow:0 7px 20px #7650d93d}
div[data-testid="stMetric"]{background:linear-gradient(135deg,#ffffffed,#ebe1ffed)!important;border:1px solid #7650d933!important;border-radius:16px!important;padding:14px!important}
div[data-testid="stMetric"] label,div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#402078!important}
[data-testid="stAlert"]{border-radius:12px}
.hero{padding:25px;border-radius:22px;background:linear-gradient(115deg,#e9e0ff,#ffebfc 52%,#e2f1ff);border:1px solid #7650d944;box-shadow:0 12px 30px #7650d91c;margin-bottom:16px}
.metric-card{padding:16px;border-radius:16px;background:linear-gradient(145deg,#fff,#f0e7ff);border:1px solid #7650d933}
.result-safe{padding:20px;border-radius:18px;background:linear-gradient(125deg,#dcf9ee,#f0fff9);border:2px solid #48b995;color:#155944}
.result-danger{padding:20px;border-radius:18px;background:linear-gradient(125deg,#fff0f5,#f0e5ff);border:2px solid #db78b9;color:#76265b}
.result-title{font-size:23px;font-weight:850}
</style>
""", unsafe_allow_html=True)

# -------------------- Session state --------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "page_nav" not in st.session_state:
    st.session_state.page_nav = "🏠 Dashboard"
if "last_analysis_result" not in st.session_state:
    st.session_state.last_analysis_result = None

PAGES = [
    "🏠 Dashboard", "🔍 Analyze Message", "📁 Batch CSV Scanner",
    "📊 Analytics", "🕒 Detection History", "ℹ️ About System"
]

def go_to_page(target):
    st.session_state.page_nav = target

# -------------------- Model setup --------------------
def first_existing(paths):
    return next((p for p in paths if os.path.isfile(p)), None)

@st.cache_resource(show_spinner=False)
def load_pickle(path):
    return joblib.load(path)

@st.cache_resource(show_spinner="Loading or preparing CyberShield AI model...")
def get_predictor():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.isfile(PIPELINE_PATH):
        obj = load_pickle(PIPELINE_PATH)
        if hasattr(obj, "predict") and hasattr(obj, "named_steps"):
            return {"kind": "pipeline", "model": obj, "vectorizer": None,
                    "source": "saved text pipeline"}

    if os.path.isfile(MODEL_PATH):
        obj = load_pickle(MODEL_PATH)
        if hasattr(obj, "predict") and hasattr(obj, "named_steps"):
            return {"kind": "pipeline", "model": obj, "vectorizer": None,
                    "source": "existing model pipeline"}
        vec_path = first_existing(VECTORIZER_CANDIDATES)
        if vec_path:
            return {"kind": "estimator", "model": obj,
                    "vectorizer": load_pickle(vec_path),
                    "source": "saved classifier + vectorizer"}

    dataset_path = first_existing(DATASET_CANDIDATES)
    if not dataset_path:
        raise FileNotFoundError(
            "Model/dataset not found. Put cyberbullying_tweets.csv beside this app, "
            "or add model/cybershield_pipeline.pkl. Dataset columns must include "
            "tweet_text and cyberbullying_type."
        )

    df = pd.read_csv(dataset_path)
    required = {"tweet_text", "cyberbullying_type"}
    if not required.issubset(df.columns):
        raise ValueError("Dataset must contain columns: tweet_text, cyberbullying_type.")
    df = df[["tweet_text", "cyberbullying_type"]].dropna()
    df["tweet_text"] = df["tweet_text"].astype(str).str.strip()
    df = df[df["tweet_text"] != ""]
    if df.empty:
        raise ValueError("Dataset contains no usable text rows.")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ])
    pipeline.fit(df["tweet_text"], df["cyberbullying_type"].astype(str))
    joblib.dump(pipeline, PIPELINE_PATH)
    return {"kind": "pipeline", "model": pipeline, "vectorizer": None,
            "source": f"trained from {os.path.basename(dataset_path)}"}

try:
    predictor = get_predictor()
    model = predictor["model"]
    vectorizer = predictor["vectorizer"]
    model_source = predictor["source"]
except Exception as exc:
    st.error("CyberShield AI model could not be prepared.")
    st.code(str(exc))
    st.info(
        "Add the dataset with tweet_text and cyberbullying_type columns, "
        "or provide a compatible saved pipeline and its matching vectorizer."
    )
    st.stop()

def get_model_classes():
    if hasattr(model, "classes_"):
        return list(model.classes_)
    if hasattr(model, "named_steps"):
        final_estimator = list(model.named_steps.values())[-1]
        classes = list(getattr(final_estimator, "classes_", []))
        if classes:
            return classes
    if os.path.isfile(CLASSES_PATH):
        try:
            return list(load_pickle(CLASSES_PATH))
        except Exception:
            pass
    return []

model_classes = get_model_classes()

def predict_text(text):
    features = [text] if predictor["kind"] == "pipeline" else vectorizer.transform([text])
    prediction = str(model.predict(features)[0])
    probabilities = None
    classes = model_classes
    if hasattr(model, "predict_proba"):
        probabilities = [float(x) for x in model.predict_proba(features)[0]]
        if hasattr(model, "classes_"):
            classes = list(model.classes_)
        elif hasattr(model, "named_steps"):
            classes = list(getattr(list(model.named_steps.values())[-1], "classes_", classes))
    confidence = max(probabilities) * 100 if probabilities else 0.0
    return prediction, probabilities, classes, confidence

def calculate_risk(prediction, confidence):
    if prediction == "not_cyberbullying":
        if confidence >= 90:
            return 5, "SAFE"
        if confidence >= 70:
            return 15, "LOW"
        return 30, "MEDIUM"
    if confidence >= 90:
        return 95, "CRITICAL"
    if confidence >= 75:
        return 80, "HIGH"
    if confidence >= 60:
        return 60, "MEDIUM"
    return 40, "LOW"

def analyze_and_store(text):
    pred, probs, classes, conf = predict_text(text)
    score, level = calculate_risk(pred, conf)
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "message": text, "prediction": pred, "confidence": conf,
        "risk_score": score, "risk_level": level,
    }
    st.session_state.history.append(record)
    return pred, probs, classes, conf, score, level

# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("## 🛡️ CyberShield AI")
    st.caption("AI Content Moderation Platform")
    st.divider()
    st.markdown("### System Status")
    st.success("Model loaded")
    st.caption(f"Source: {model_source}")
    st.divider()
    page = st.radio("Select Module", PAGES, key="page_nav")
    st.divider()
    st.caption("B.Sc. Data Science Project")

# -------------------- Animated header --------------------
components.html("""
<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}html,body{margin:0;width:100%;height:240px;overflow:hidden;background:transparent;font-family:Arial,sans-serif}
.scene{height:225px;position:relative;overflow:hidden;border-radius:22px;background:linear-gradient(115deg,#08122b,#1b1f53,#351353);border:1px solid #67e8f977;box-shadow:0 0 28px #22d3ee18;color:#effaff}
canvas{position:absolute;inset:0;width:100%;height:100%}
.content{position:absolute;inset:0;display:flex;align-items:center;justify-content:space-between;padding:25px 30px;pointer-events:none}
.kicker{font-size:10px;letter-spacing:2.5px;text-transform:uppercase;color:#67e8f9;font-weight:bold;margin-bottom:10px}
h1{font-size:clamp(25px,3.4vw,39px);line-height:1.05;margin:0 0 10px;color:white}
.sub{font-size:13px;color:#c7d2fe;max-width:520px;line-height:1.5}
.status{display:inline-flex;align-items:center;gap:8px;margin-top:15px;padding:7px 11px;border:1px solid #22d3ee55;border-radius:30px;background:#082f4966;color:#a5f3fc;font-size:10px}
.dot{width:7px;height:7px;border-radius:50%;background:#34d399;box-shadow:0 0 10px #34d399;animation:pulse 1.6s infinite}
.ai{width:120px;height:120px;position:relative;display:grid;place-items:center;margin-right:20px;flex-shrink:0}
.ring{position:absolute;inset:0;border:1px solid #67e8f988;border-radius:50%;animation:spin 9s linear infinite}
.ring:before,.ring:after{content:'';position:absolute;width:8px;height:8px;background:#67e8f9;border-radius:50%;box-shadow:0 0 12px #22d3ee;left:15px;top:15px}
.ring:after{left:auto;top:auto;right:8px;bottom:27px;background:#c084fc}
.ring.two{inset:10px;border-color:#a78bfa99;animation:spin 6s linear infinite reverse}
.core{width:74px;height:74px;border-radius:23px;display:grid;place-items:center;font-size:36px;background:linear-gradient(145deg,#164e63,#312e81 65%,#581c87);border:1px solid #a5f3fcaa;box-shadow:inset 0 0 18px #67e8f933,0 0 28px #6366f155;animation:float 3s ease-in-out infinite}
@keyframes spin{to{transform:rotate(360deg)}}@keyframes float{50%{transform:translateY(-5px)}}@keyframes pulse{50%{opacity:.4;transform:scale(.75)}}
@media(max-width:560px){.content{padding:18px}.ai{width:76px;height:76px;margin-right:0}.core{width:52px;height:52px;font-size:26px}.sub{font-size:11px}.kicker{letter-spacing:1px}}
</style></head><body><div class="scene" id="scene"><canvas id="particles"></canvas>
<div class="content"><div><div class="kicker">AI-powered content protection</div><h1>🛡️ CyberShield AI</h1>
<div class="sub">Cyberbullying Detection &amp; Content Moderation Platform</div>
<div class="status"><span class="dot"></span> AI INTERFACE READY • HUMAN REVIEW SUPPORTED</div></div>
<div class="ai"><div class="ring"></div><div class="ring two"></div><div class="core">🧠</div></div></div></div>
<script>
(()=>{const c=document.getElementById('particles'),s=document.getElementById('scene'),x=c.getContext('2d');let w,h,p=[];
function resize(){let r=s.getBoundingClientRect();w=c.width=r.width;h=c.height=r.height;p=Array.from({length:Math.min(65,Math.floor(w/12))},()=>({x:Math.random()*w,y:Math.random()*h,vx:(Math.random()-.5)*.35,vy:(Math.random()-.5)*.35,r:Math.random()*1.8+.5}))}
function draw(){x.clearRect(0,0,w,h);p.forEach((a,i)=>{a.x+=a.vx;a.y+=a.vy;if(a.x<0||a.x>w)a.vx*=-1;if(a.y<0||a.y>h)a.vy*=-1;x.beginPath();x.arc(a.x,a.y,a.r,0,7);x.fillStyle='#67e8f9';x.fill();for(let j=i+1;j<p.length;j++){let b=p[j],d=Math.hypot(a.x-b.x,a.y-b.y);if(d<78){x.beginPath();x.moveTo(a.x,a.y);x.lineTo(b.x,b.y);x.strokeStyle='rgba(103,232,249,'+(1-d/78)*.22+')';x.stroke()}}});requestAnimationFrame(draw)}
resize();window.addEventListener('resize',resize);draw()})();
</script></body></html>
""", height=240, scrolling=False)

# -------------------- Interactive command center --------------------
components.html("""
<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font-family:Arial;background:transparent;color:#f5f3ff}
.panel{padding:20px;border-radius:20px;background:linear-gradient(130deg,#100c2b,#21134b,#101d3c);border:1px solid #a78bfa55}
.top{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap}.eyebrow{font-size:10px;letter-spacing:2px;color:#67e8f9;font-weight:bold}
h2{font-size:21px;margin:8px 0;color:white}.desc{font-size:12px;color:#c4b5fd;line-height:1.6;max-width:480px}
.orb{width:86px;height:86px;display:grid;place-items:center;border-radius:50%;background:radial-gradient(circle at 35% 25%,#67e8f9,#6366f1 45%,#581c87 80%);border:2px solid #a5f3fc;box-shadow:0 0 20px #22d3ee88;animation:float 3s infinite;cursor:pointer;font-size:38px}
.features{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:20px}.feature{padding:13px;border:1px solid #a78bfa35;border-radius:13px;background:#ffffff0c;cursor:pointer;transition:.2s}.feature:hover{transform:translateY(-4px);border-color:#67e8f9;background:#8b5cf628}
.feature b{display:block;font-size:12px;color:#fff;margin:7px 0}.feature span{font-size:10px;line-height:1.5;color:#c4b5fd}.ico{font-size:22px}
#msg{font-size:11px;color:#67e8f9;margin-top:14px;min-height:16px}
@keyframes float{50%{transform:translateY(-6px)}}@media(max-width:500px){.features{grid-template-columns:1fr}}
</style></head><body><div class="panel"><div class="top"><div><div class="eyebrow">✦ INTELLIGENT CONTENT PROTECTION</div><h2>AI Command Center</h2><div class="desc">Explore text screening, risk indicators and insights in your AI moderation workspace.</div></div><div class="orb" id="orb" onclick="demo()">🧠</div></div>
<div class="features">
<div class="feature" onclick="info('Text Intelligence','Use Analyze Message to classify a text using the connected model.')"><div class="ico">🔍</div><b>Text Intelligence</b><span>Message classification and screening</span></div>
<div class="feature" onclick="info('Threat Monitor','Review flagged model predictions before taking action.')"><div class="ico">🛡️</div><b>Threat Monitor</b><span>Risk indicators and moderation review</span></div>
<div class="feature" onclick="info('AI Insights','Open Analytics to explore categories and history.')"><div class="ico">📊</div><b>AI Insights</b><span>Category trends and detection history</span></div>
</div><div id="msg">✨ Ready. Click the brain or a feature card.</div></div>
<script>
function info(t,d){document.getElementById('msg').textContent='✦ '+t+': '+d}
function demo(){let o=document.getElementById('orb');o.animate([{transform:'scale(1)'},{transform:'scale(1.2) rotate(12deg)'},{transform:'scale(1)'}],{duration:900});document.getElementById('msg').textContent='Visual animation demo. Run Analyze Message for a real model prediction.'}
</script></body></html>
""", height=300, scrolling=False)

# -------------------- Dashboard --------------------
if page == "🏠 Dashboard":
    st.markdown("## 📊 Interactive Dashboard")
    history = st.session_state.history
    total = len(history)
    flagged = sum(1 for r in history if r.get("prediction") != "not_cyberbullying")
    safe = total - flagged
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Messages Analyzed", total)
    c2.metric("Flagged Messages", flagged)
    c3.metric("Safe Predictions", safe)
    c4.metric("Flagged Rate", f"{flagged / total * 100:.1f}%" if total else "0.0%")
    left, right = st.columns(2)
    with left:
        st.markdown("### 📂 Category Statistics")
        if history:
            counts = pd.DataFrame(history)["prediction"].value_counts()
            counts.index = [str(x).replace("_", " ").title() for x in counts.index]
            st.bar_chart(counts)
        else:
            st.info("No analysis yet. Open Analyze Message to begin.")
    with right:
        st.markdown("### 🚨 Moderation Overview")
        if history:
            st.bar_chart(pd.DataFrame(history)["risk_level"].value_counts())
        else:
            st.info("Risk statistics appear after the first analysis.")
    st.markdown("### ⚡ Quick Navigation")
    a, b, c = st.columns(3)
    a.button("🔍 Analyze Message", use_container_width=True, on_click=go_to_page, args=("🔍 Analyze Message",))
    b.button("📁 Batch CSV Scanner", use_container_width=True, on_click=go_to_page, args=("📁 Batch CSV Scanner",))
    c.button("🕒 Detection History", use_container_width=True, on_click=go_to_page, args=("🕒 Detection History",))
    st.caption("Predictions are screening suggestions, not definitive judgments. Human review is recommended.")

# -------------------- Single message analysis --------------------
elif page == "🔍 Analyze Message":
    st.markdown("## 🔍 AI Message Analysis")
    st.info("Enter a social media message and run the model to inspect its prediction.")
    user_text = st.text_area(
        "Message Content", placeholder="Paste a social media message here...",
        height=150, max_chars=10000, key="analysis_message_input"
    )
    if st.button("🔍 Analyze Message", type="primary", use_container_width=True):
        if not user_text.strip():
            st.warning("Please enter a message before analysis.")
            st.session_state.last_analysis_result = None
        else:
            try:
                with st.spinner("🧠 CyberShield AI is analyzing the message..."):
                    result = analyze_and_store(user_text.strip())
                st.session_state.last_analysis_result = {
                    "message": user_text.strip(), "prediction": result[0],
                    "probabilities": result[1], "classes_for_probs": result[2],
                    "confidence": result[3], "risk_score": result[4],
                    "risk_level": result[5],
                }
            except Exception as exc:
                st.error("Prediction failed. Check model and vectorizer compatibility.")
                st.code(str(exc))

    last = st.session_state.last_analysis_result
    if last:
        pred = last["prediction"]
        probs = last["probabilities"]
        classes = last["classes_for_probs"]
        conf = last["confidence"]
        score = last["risk_score"]
        level = last["risk_level"]
        is_safe = pred == "not_cyberbullying"
        color = "#22c55e" if is_safe else "#f472b6"
        status = "SCREENING COMPLETE" if is_safe else "FLAGGED FOR REVIEW"
        gauge = min(100, max(0, conf)) if probs is not None else 0
        import html as html_lib
        st.markdown("### 🛰️ Live Detection Status")
        st.markdown(
            f"""
            <style>
            .live-panel{{padding:20px;border-radius:20px;background:linear-gradient(135deg,#100c2b,#21134b,#101d3c);border:1px solid #8b5cf666;color:#f5f3ff;margin:10px 0 20px}}
            .live-status{{color:{color};font-size:12px;font-weight:800;letter-spacing:1.4px}}
            .live-dot{{display:inline-block;width:9px;height:9px;border-radius:50%;background:{color};box-shadow:0 0 12px {color};margin-right:8px;animation:pulse 1.4s infinite}}
            .live-grid{{display:grid;grid-template-columns:125px 1fr;gap:22px;align-items:center;margin-top:18px}}
            .gauge{{width:112px;height:112px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(#22d3ee {gauge}%,#ffffff18 0);box-shadow:0 0 24px #22d3ee22;animation:gaugeIn 1s ease-out both}}
            .gauge-inner{{width:88px;height:88px;border-radius:50%;display:flex;flex-direction:column;justify-content:center;align-items:center;background:#171333;color:white}}
            .gauge-value{{font-size:18px;font-weight:800}}.gauge-label{{font-size:9px;color:#c4b5fd;margin-top:4px}}
            .shield{{font-size:53px;display:inline-block;filter:drop-shadow(0 0 12px {color});animation:shieldFloat 2.5s ease-in-out infinite}}
            .live-title{{font-size:19px;font-weight:800;margin:7px 0;color:white}}.live-detail{{font-size:12px;line-height:1.8;color:#c4b5fd}}
            @keyframes pulse{{50%{{opacity:.4;transform:scale(.8)}}}}@keyframes shieldFloat{{50%{{transform:translateY(-5px) scale(1.04)}}}}@keyframes gaugeIn{{from{{transform:scale(.8);opacity:.3}}to{{transform:scale(1);opacity:1}}}}
            @media(max-width:450px){{.live-grid{{grid-template-columns:1fr;text-align:center;justify-items:center}}}}
            @media(prefers-reduced-motion:reduce){{.live-panel *, .gauge, .shield{{animation:none!important}}}}
            </style>
            <div class="live-panel">
              <div class="live-status"><span class="live-dot"></span>{status}</div>
              <div class="live-grid">
                <div class="gauge"><div class="gauge-inner"><div class="gauge-value">{f"{conf:.2f}%" if probs is not None else "N/A"}</div><div class="gauge-label">MODEL CONFIDENCE</div></div></div>
                <div><div class="shield">🛡️</div>
                  <div class="live-title">{"No bullying predicted" if is_safe else "Review recommended"}</div>
                  <div class="live-detail">Predicted category: <b>{html_lib.escape(pred.replace("_"," ").title())}</b><br>
                  Review level: <b>{html_lib.escape(str(level))}</b><br>Review score: <b>{score}/100</b></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### 🎯 AI Analysis Result")
        st.markdown("**Analyzed message:**")
        st.code(last["message"])
        if is_safe:
            st.markdown(
                '<div class="result-safe"><div class="result-title">🟢 Non-cyberbullying prediction</div>'
                '<p>The model did not classify this message as cyberbullying. This does not guarantee the message is safe.</p></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="result-danger"><div class="result-title">🚩 Flagged for human review</div>'
                '<p>Predicted category: ' + html_lib.escape(pred.replace("_", " ").title()) +
                '. Review the message before making a decision.</p></div>',
                unsafe_allow_html=True
            )
        x, y, z = st.columns(3)
        x.metric("🤖 Predicted Category", pred.replace("_", " ").title())
        y.metric("🎯 Model Confidence", f"{conf:.2f}%" if probs is not None else "Unavailable")
        z.metric("🛡️ Review Score", f"{score}/100")
        st.markdown(f"**Review level:** `{level}`")
        if probs is not None and classes:
            prob_df = pd.DataFrame({
                "Category": [str(c).replace("_", " ").title() for c in classes],
                "Probability (%)": [round(p * 100, 2) for p in probs],
            }).sort_values("Probability (%)", ascending=False)
            st.markdown("### 📊 Category probabilities")
            st.bar_chart(prob_df.set_index("Category"))
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
        else:
            st.info("This model does not provide probability scores.")
        st.warning("AI predictions can be wrong. Have a human review flagged content.")
    else:
        st.info("No prediction yet. Enter a message and click Analyze Message.")

# -------------------- Batch CSV scanner --------------------
elif page == "📁 Batch CSV Scanner":
    st.markdown("## 📁 Batch CSV Scanner")
    st.write("Upload a CSV containing text. The default column name is `tweet_text`.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            st.write("Preview", batch_df.head(5))
            cols = list(batch_df.columns)
            if not cols:
                st.error("The CSV has no columns.")
            else:
                selected = st.selectbox("Select message/text column", cols, index=cols.index("tweet_text") if "tweet_text" in cols else 0)
                if st.button("🚀 Analyze CSV", type="primary"):
                    texts = batch_df[selected].fillna("").astype(str).tolist()
                    results = []
                    progress = st.progress(0)
                    for i, value in enumerate(texts):
                        if value.strip():
                            pred, probs, _, conf = predict_text(value.strip())
                            score, level = calculate_risk(pred, conf)
                            results.append({"message": value, "prediction": pred, "confidence": round(conf, 2), "risk_score": score, "risk_level": level})
                        else:
                            results.append({"message": value, "prediction": "empty_message", "confidence": 0.0, "risk_score": 0, "risk_level": "NOT_ANALYZED"})
                        progress.progress((i + 1) / max(len(texts), 1))
                    result_df = pd.DataFrame(results)
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.history.extend([
                        {"timestamp": now, **row} for row in results if row["prediction"] != "empty_message"
                    ])
                    st.success(f"Finished analyzing {len(results)} rows.")
                    st.dataframe(result_df, use_container_width=True, hide_index=True)
                    st.download_button("⬇️ Download results CSV", result_df.to_csv(index=False).encode("utf-8-sig"), file_name="cybershield_batch_results.csv", mime="text/csv")
        except Exception as exc:
            st.error("Could not read or analyze this CSV file.")
            st.code(str(exc))

# -------------------- Analytics --------------------
elif page == "📊 Analytics":
    st.markdown("## 📊 CyberShield Analytics")
    if not st.session_state.history:
        st.info("No analysis data available yet. Analyze a message first.")
    else:
        df = pd.DataFrame(st.session_state.history)
        a, b = st.columns(2)
        with a:
            st.markdown("### Risk Distribution")
            st.bar_chart(df["risk_level"].value_counts())
        with b:
            st.markdown("### Detection Categories")
            counts = df["prediction"].value_counts()
            counts.index = [str(x).replace("_", " ").title() for x in counts.index]
            st.bar_chart(counts)
        st.markdown("### Analysis Summary")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Export analysis history", df.to_csv(index=False).encode("utf-8-sig"), file_name="cybershield_history.csv", mime="text/csv")

# -------------------- Detection history --------------------
elif page == "🕒 Detection History":
    st.markdown("## 🕒 Detection History")
    if not st.session_state.history:
        st.info("No messages have been analyzed in this session.")
    else:
        df = pd.DataFrame(st.session_state.history)
        shown = df.copy()
        shown["prediction"] = shown["prediction"].astype(str).str.replace("_", " ").str.title()
        st.dataframe(shown, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download history CSV", df.to_csv(index=False).encode("utf-8-sig"), file_name="cybershield_history.csv", mime="text/csv")
        if st.button("🗑️ Clear Detection History"):
            st.session_state.history = []
            st.session_state.last_analysis_result = None
            st.rerun()

# -------------------- About --------------------
elif page == "ℹ️ About System":
    st.markdown("## ℹ️ About CyberShield AI")
    st.write("CyberShield AI is an NLP and machine-learning prototype for screening text that may contain cyberbullying.")
    st.markdown("### AI Pipeline")
    st.code("Social media text → TF-IDF → Logistic Regression → Category prediction → Review indicator → Human moderation")
    st.markdown("### Supported categories")
    if model_classes:
        for category in model_classes:
            st.write(f"• {str(category).replace('_', ' ').title()}")
    else:
        st.info("Categories are read from the loaded model when available.")
    st.warning("Prototype only. Validate model accuracy, fairness, privacy and security before real-world use. Human review is required.")

st.divider()
st.caption("🛡️ CyberShield AI | AI-Based Cyberbullying Detection System | B.Sc. Data Science Project")
