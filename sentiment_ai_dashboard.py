import streamlit as st
import torch
import re
import html
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==============================================================================
# 1. PAGE CONFIGURATION & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="SENTIMENTFLIX | AI Emotion Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_DIR = "bert_sentiment_model"
LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABELS_BILINGUAL = {
    0: "Negative • سلبي",
    1: "Neutral • محايد",
    2: "Positive • إيجابي"
}
COLORS = {
    "Negative": "#E50914",  # Netflix Signature Red
    "Neutral": "#A3A3A3",   # Sleek Silver/Gray
    "Positive": "#22C55E"   # Crisp Emerald Green
}
EMOJI = {"Negative": "🔥", "Neutral": "⚖️", "Positive": "✨"}

# ==============================================================================
# 2. NETFLIX CINEMA DASHBOARD CSS (PURE BLACK & NETFLIX RED)
# ==============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Cairo:wght@400;600;700;900&family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

.stApp {
    background-color: #080808;
    background-image: 
        radial-gradient(circle at 85% 10%, rgba(229, 9, 20, 0.18) 0%, transparent 45%),
        radial-gradient(circle at 10% 90%, rgba(185, 28, 28, 0.12) 0%, transparent 45%);
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif;
}

.block-container {
    max-width: 96% !important;
    padding-top: 1.2rem !important;
    padding-bottom: 3rem !important;
}

.netflix-navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 28px;
    background: linear-gradient(180deg, rgba(0,0,0,0.95) 0%, rgba(15,15,15,0.85) 100%);
    border-bottom: 1px solid rgba(229, 9, 20, 0.35);
    border-radius: 16px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.8);
}

.brand-logo {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 36px;
    letter-spacing: 3px;
    color: #E50914;
    text-shadow: 0 0 20px rgba(229, 9, 20, 0.6);
    margin: 0;
    line-height: 1;
}

.brand-sub {
    font-size: 12px;
    color: #A3A3A3;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.live-badge {
    background: rgba(229, 9, 20, 0.15);
    border: 1px solid #E50914;
    color: #FF4D4D;
    padding: 6px 14px;
    border-radius: 50px;
    font-size: 13px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 8px;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    background-color: #E50914;
    border-radius: 50%;
    box-shadow: 0 0 10px #E50914;
    animation: pulseAnim 1.5s infinite;
}

@keyframes pulseAnim {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(229, 9, 20, 0.7); }
    70% { transform: scale(1.2); box-shadow: 0 0 0 8px rgba(229, 9, 20, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(229, 9, 20, 0); }
}

.ticker-wrap {
    width: 100%;
    overflow: hidden;
    background: #111111;
    border-top: 1px solid #262626;
    border-bottom: 1px solid #262626;
    padding: 10px 0;
    margin-bottom: 24px;
    border-radius: 10px;
}

.ticker-move {
    display: inline-block;
    white-space: nowrap;
    animation: tickerSlide 28s linear infinite;
    font-size: 14px;
    font-weight: 600;
    color: #E5E5E5;
}

.ticker-highlight {
    color: #E50914;
    font-weight: 800;
}

@keyframes tickerSlide {
    0%   { transform: translateX(65%); }
    100% { transform: translateX(-100%); }
}

.billboard-hero {
    position: relative;
    padding: 45px 48px;
    border-radius: 24px;
    background: linear-gradient(90deg, #0A0A0A 0%, rgba(15, 15, 15, 0.92) 55%, rgba(229, 9, 20, 0.22) 100%);
    border: 1px solid #262626;
    border-left: 6px solid #E50914;
    box-shadow: 0 25px 60px rgba(0, 0, 0, 0.9);
    margin-bottom: 28px;
    overflow: hidden;
}

.billboard-tag {
    display: inline-block;
    background: #E50914;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 800;
    padding: 5px 12px;
    border-radius: 4px;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 14px;
}

.billboard-title {
    font-size: clamp(32px, 4.5vw, 54px);
    font-weight: 900;
    line-height: 1.15;
    margin: 0 0 14px 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #F5F5F5 60%, #E50914 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.billboard-desc {
    font-size: 17px;
    color: #D4D4D4;
    max-width: 820px;
    line-height: 1.7;
    margin: 0;
}

.nf-card {
    background: #121212;
    border: 1px solid #262626;
    border-radius: 18px;
    padding: 28px;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.75);
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    height: 100%;
}

.nf-card:hover {
    border-color: #E50914;
    box-shadow: 0 15px 40px rgba(229, 9, 20, 0.15);
    transform: translateY(-2px);
}

.section-header {
    font-size: 20px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 10px;
}

.section-header span {
    color: #E50914;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #141414, #0C0C0C);
    border: 1px solid #262626;
    border-top: 3px solid #E50914;
    padding: 20px 22px;
    border-radius: 16px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.6);
}

div[data-testid="stMetricValue"] {
    font-size: 28px !important;
    font-weight: 900 !important;
    color: #FFFFFF !important;
}

div[data-testid="stMetricLabel"] {
    color: #A3A3A3 !important;
    font-weight: 700 !important;
    font-size: 14px !important;
}

.stTextArea textarea {
    background-color: #0A0A0A !important;
    color: #FFFFFF !important;
    border: 1px solid #333333 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    padding: 16px !important;
    transition: all 0.3s ease;
}

.stTextArea textarea:focus {
    border-color: #E50914 !important;
    box-shadow: 0 0 0 2px rgba(229, 9, 20, 0.25) !important;
}

.stButton > button {
    border-radius: 10px !important;
    font-weight: 800 !important;
    font-size: 16px !important;
    letter-spacing: 0.5px;
    border: none !important;
    background: #E50914 !important;
    color: #FFFFFF !important;
    padding: 0.85rem 1.8rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 6px 20px rgba(229, 9, 20, 0.4) !important;
}

.stButton > button:hover {
    background: #F40612 !important;
    transform: scale(1.015);
    box-shadow: 0 10px 30px rgba(229, 9, 20, 0.65) !important;
}

.verdict-box {
    border-radius: 20px;
    padding: 36px 28px;
    background: linear-gradient(160deg, #161616 0%, #0A0A0A 100%);
    border: 2px solid;
    text-align: center;
    animation: fadeUp 0.45s ease-out;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}

.stProgress > div > div > div > div {
    background-color: #E50914 !important;
}

section[data-testid="stSidebar"] {
    background-color: #050505 !important;
    border-right: 1px solid #1F1F1F !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. MODEL LOADING & PREPROCESSING
# ==============================================================================
@st.cache_resource(show_spinner="Initializing DistilBERT Neural Engine...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    model.eval()
    return tokenizer, model

def light_clean(text: str) -> str:
    """Removes URLs, HTML tags, @mentions, hashtags, and redundant whitespace."""
    text = str(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'@\w+', '', text)
    text = text.replace("#", "")
    return re.sub(r'\s+', ' ', text).strip()

# ==============================================================================
# 4. BUILT-IN BILINGUAL MINI AI ASSISTANT
# ==============================================================================
def get_mini_ai_response(user_query: str) -> str:
    q = user_query.lower().strip()
    
    if any(w in q for w in ["ايه", "يعمل", "فكرة", "وظيفة", "what", "about", "مشروع", "site"]):
        return (
            "🎬 **Welcome to SENTIMENTFLIX!**\n\n"
            "هذا الموقع عبارة عن **لوحة تحكم ذكية لتحليل المشاعر (AI Sentiment Dashboard)**. "
            "ببساطة، تكتب أي جملة أو تقييم (Review) أو تغريدة، ويقوم الذكاء الاصطناعي بقراءتها وتحليل الحالة الشعورية وراءها:\n"
            "- ✨ **Positive (إيجابي)**\n"
            "- ⚖️ **Neutral (محايد)**\n"
            "- 🔥 **Negative (سلبي)**"
        )
    elif any(w in q for w in ["ازاي", "استخدم", "طريقة", "how", "use", "خطوات", "start"]):
        return (
            "⚡ **How to Use • طريقة الاستخدام:**\n\n"
            "1. اكتب النص الإنجليزي في صندوق **Input Console** (أو استخدم المايك للتحدث).\n"
            "2. اضغط على الزر الأحمر **ANALYZE SENTIMENT • تحليل الآن**.\n"
            "3. شاهد النتيجة فوراً مع نسبة الثقة (Confidence Score) وتحليل الاحتمالات الكامل."
        )
    elif any(w in q for w in ["موديل", "نموذج", "distilbert", "bert", "model", "ai", "engine"]):
        return (
            "🧠 **AI Engine • محرك الذكاء الاصطناعي:**\n\n"
            "نستخدم نموذج **DistilBERT** (وهو نسخة فائقة السرعة ومطورة من Google BERT). "
            "تم تدريبه وتخصيصه (Fine-Tuned) لفهم السياق العاطفي للكلمات بدقة عالية، ويعمل **Offline** بالكامل داخل السيرفر."
        )
    elif any(w in q for w in ["عربي", "لغة", "انجليزي", "language", "arabic", "english"]):
        return (
            "🌐 **Language Support • دعم اللغات:**\n\n"
            "واجهة الداشبورد والمساعد الذكي مصممان باللغتين **العربية والإنجليزية**، "
            "بينما محرك التحليل (DistilBERT) مُدرّب خصيصاً على **النصوص الإنجليزية** لتحقيق أعلى دقة ممكنة."
        )
    else:
        return (
            "🤖 **أنا مساعدك الذكي داخل المنصة!** اسألني عن:\n"
            "- **What is this platform? (ما فكرة الموقع؟)**\n"
            "- **How to analyze text? (كيف أستخدم الأداة؟)**\n"
            "- **Tell me about DistilBERT (ما هو المحرك المستخدم؟)**"
        )

# ==============================================================================
# 5. SIDEBAR: NETFLIX-STYLE AI CONCIERGE
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style="padding: 18px; border-radius: 14px; background: linear-gradient(135deg, #1A0507 0%, #0D0D0D 100%); border: 1px solid #E50914; text-align: center;">
        <div style="font-size: 28px; margin-bottom: 4px;">🤖</div>
        <div style="font-weight: 900; font-size: 18px; color: #FFFFFF; letter-spacing: 0.5px;">AI CONCIERGE</div>
        <div style="font-size: 13px; color: #E50914; font-weight: 700;">المساعد الذكي للمنصة</div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")

    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = [
            {
                "role": "assistant",
                "content": "أهلاً بك في **SENTIMENTFLIX**! 🎬\nأنا مساعدك الذكي هنا، اسألني أي شيء بالعربي أو الإنجليزي عن فكرة الداشبورد أو طريقة عمل الذكاء الاصطناعي!"
            }
        ]

    st.markdown("<div style='font-size:13px; color:#A3A3A3; font-weight:700; margin-bottom:8px;'>⚡ QUICK PROMPTS • أسئلة سريعة</div>", unsafe_allow_html=True)
    
    if st.button("🎬 What is this app? • ما فكرة الموقع؟", use_container_width=True):
        st.session_state.ai_messages.append({"role": "user", "content": "ما فكرة الموقع؟"})
        st.session_state.ai_messages.append({"role": "assistant", "content": get_mini_ai_response("فكرة")})

    if st.button("⚡ How to use? • طريقة الاستخدام", use_container_width=True):
        st.session_state.ai_messages.append({"role": "user", "content": "كيف أستخدم الموقع؟"})
        st.session_state.ai_messages.append({"role": "assistant", "content": get_mini_ai_response("استخدم")})

    if st.button("🧠 About DistilBERT • عن المحرك", use_container_width=True):
        st.session_state.ai_messages.append({"role": "user", "content": "حدثني عن نموذج DistilBERT"})
        st.session_state.ai_messages.append({"role": "assistant", "content": get_mini_ai_response("موديل")})

    st.divider()

    chat_box = st.container(height=340)
    with chat_box:
        for msg in st.session_state.ai_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if user_prompt := st.chat_input("Ask AI anything... اسأل المساعد"):
        st.session_state.ai_messages.append({"role": "user", "content": user_prompt})
        ai_reply = get_mini_ai_response(user_prompt)
        st.session_state.ai_messages.append({"role": "assistant", "content": ai_reply})
        st.rerun()

# ==============================================================================
# 6. MAIN DASHBOARD: TOP NAVBAR, MOVING TICKER & HERO BILLBOARD
# ==============================================================================
st.markdown("""
<div class="netflix-navbar">
    <div>
        <div class="brand-logo">SENTIMENTFLIX</div>
        <div class="brand-sub">AI Emotion Intelligence & NLP Dashboard</div>
    </div>
    <div class="live-badge">
        <span class="pulse-dot"></span>
        <span>DISTILBERT ENGINE ONLINE</span>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="ticker-wrap">
    <div class="ticker-move">
        <span class="ticker-highlight">● LIVE AI SYSTEM:</span> مرحباً بك في منصة تحليل المشاعر الاحترافية (Sentiment Analysis Dashboard) &nbsp;&nbsp;✦&nbsp;&nbsp;
        <span class="ticker-highlight">● POWERED BY DISTILBERT:</span> اكتشف المشاعر الحقيقية خلف التغريدات والآراء في أجزاء من الثانية &nbsp;&nbsp;✦&nbsp;&nbsp;
        <span class="ticker-highlight">● SMART CLASSIFICATION:</span> تصنيف دقيق إلى إيجابي (Positive)، محايد (Neutral)، وسلبي (Negative) &nbsp;&nbsp;✦&nbsp;&nbsp;
        <span class="ticker-highlight">● NEED HELP?:</span> جرب التحدث مع المساعد الذكي (AI Concierge) في القائمة الجانبية!
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="billboard-hero">
    <div class="billboard-tag">★ FEATURED AI WORKSPACE • منصة الذكاء الاصطناعي</div>
    <h1 class="billboard-title">Decode Human Emotions with AI<br>اكتشف مشاعر النصوص بدقة سينمائية</h1>
    <p class="billboard-desc">
        منصة متكاملة مدعومة بنموذج <b>DistilBERT Transformer</b> لتحليل النصوص الإنجليزية واستخراج النبرة العاطفية 
        (Sentiment Polarity) فوراً. أدخل أي جملة، تقييم منتج، أو منشور وشاهد التحليل البياني المباشر.
    </p>
</div>
""", unsafe_allow_html=True)

kpi1, kpi2, kpi3, kpi4 = st.columns(4, gap="medium")
with kpi1:
    st.metric("AI ARCHITECTURE • المحرك", "DistilBERT", "Fine-Tuned NLP")
with kpi2:
    st.metric("CLASSIFICATION • التصنيف", "3 Classes", "Pos • Neu • Neg")
with kpi3:
    st.metric("CONTEXT WINDOW • السعة", "128 Tokens", "High-Speed Inference")
with kpi4:
    st.metric("SYSTEM STATUS • الحالة", "Active • جاهز", "100% Local Model")

st.write("")

try:
    tokenizer, model = load_model()
    model_ready = True
except Exception as e:
    model_ready = False
    st.error("⚠️ Model Error: لم يتم العثور على مجلد `bert_sentiment_model` بجانب ملف التطبيق.")
    with st.expander("Technical Error Details • تفاصيل الخطأ"):
        st.exception(e)

# ==============================================================================
# 7. MAIN WORKSPACE: 2-COLUMN PRO STUDIO
# ==============================================================================
col_main, col_guide = st.columns([1.35, 0.65], gap="large")

with col_main:
    st.markdown('<div class="nf-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>▶</span> INPUT CONSOLE • مساحة تحليل النصوص</div>', unsafe_allow_html=True)
    st.caption("Enter an English sentence, review, or tweet below • اكتب الجملة الإنجليزية المراد تحليلها أو اختر مثالاً:")

    presets = {
        "Select a sample preset... • اختر مثالاً جاهزاً للتجربة": "",
        "✨ Positive: I absolutely love this platform, the design is breathtaking!": "I absolutely love this platform, the design is breathtaking!",
        "⚖️ Neutral: The update was released yesterday as scheduled by the team.": "The update was released yesterday as scheduled by the team.",
        "🔥 Negative: This is the worst experience ever, completely disappointed.": "This is the worst experience ever, completely disappointed."
    }

    chosen_preset = st.selectbox("Quick Presets • أمثلة سريعة:", list(presets.keys()))
    
    # Voice-to-Text Microphone Component (Web Speech API - Zero external pip libraries)
    st.components.v1.html("""
    <div style="display:flex; align-items:center; justify-content:space-between; gap:12px; background:#0A0A0A; border:1px solid #262626; padding:10px 14px; border-radius:12px; font-family:sans-serif;">
        <button id="micBtn" onclick="toggleVoice()" style="background:#1A0507; color:#FF4D4D; border:1px solid #E50914; padding:8px 16px; border-radius:8px; font-weight:700; font-size:13px; cursor:pointer; display:flex; align-items:center; gap:8px; transition:0.2s;">
            <span id="micIcon">🎙️</span>
            <span id="micLabel">Speak in English • تحدث بالمايك</span>
        </button>
        <span id="micStatus" style="color:#A3A3A3; font-size:12px;">Click mic & speak • اضغط وتحدث بالإنجليزية</span>
    </div>
    <script>
        let recognition;
        let isRecording = false;
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

        function updateParentTextArea(text) {
            const parentDoc = window.parent.document;
            const textareas = parentDoc.querySelectorAll('textarea');
            if (textareas.length > 0) {
                const ta = textareas[0];
                const nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value").set;
                nativeSetter.call(ta, text);
                ta.dispatchEvent(new Event('input', { bubbles: true }));
            }
        }

        function toggleVoice() {
            const btn = document.getElementById('micBtn');
            const label = document.getElementById('micLabel');
            const status = document.getElementById('micStatus');

            if (!SpeechRecognition) {
                status.innerText = "⚠️ Browser doesn't support Speech API (Use Chrome/Edge)";
                status.style.color = "#E50914";
                return;
            }

            if (isRecording) {
                recognition.stop();
                return;
            }

            recognition = new SpeechRecognition();
            recognition.lang = 'en-US';
            recognition.interimResults = true;
            recognition.continuous = false;

            recognition.onstart = () => {
                isRecording = true;
                btn.style.background = "#E50914";
                btn.style.color = "#FFFFFF";
                label.innerText = "Listening... • جاري الاستماع";
                status.innerText = "🔴 Speak now... تحدث الآن";
                status.style.color = "#FF4D4D";
            };

            recognition.onresult = (event) => {
                let transcript = "";
                for (let i = event.resultIndex; i < event.results.length; i++) {
                    transcript += event.results[i][0].transcript;
                }
                updateParentTextArea(transcript);
                status.innerText = "✅ Captured! • تم التقاط الصوت";
                status.style.color = "#22C55E";
            };

            recognition.onerror = (event) => {
                status.innerText = "⚠️ Error: " + event.error;
                status.style.color = "#E50914";
            };

            recognition.onend = () => {
                isRecording = false;
                btn.style.background = "#1A0507";
                btn.style.color = "#FF4D4D";
                label.innerText = "Speak in English • تحدث بالمايك";
            };

            recognition.start();
        }
    </script>
    """, height=62)

    text_input = st.text_area(
        "Target Text • النص المستهدف:",
        value=presets[chosen_preset],
        height=175,
        placeholder="Type, paste, or use the mic above... e.g., 'This movie was an absolute masterpiece!'"
    )

    run_analysis = st.button("▶ ANALYZE SENTIMENT • ابدأ التحليل الذكي", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_guide:
    st.markdown('<div class="nf-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>⚡</span> HOW IT WORKS • دليل المنصة</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="color:#D4D4D4; font-size:15px; line-height:1.8; margin-top:10px;">
        <b>1. Text Sanitization • تنظيف النص:</b><br>
        حذف الروابط والرموز تلقائياً للتركيز على جوهر الكلام.<br><br>
        <b>2. Neural Tokenization • المعالجة اللغوية:</b><br>
        تحويل الكلمات إلى تمثيل رقمي يفهمه نموذج <b>DistilBERT</b>.<br><br>
        <b>3. Sentiment Verdict • النتيجة النهائية:</b><br>
        حساب احتمالات المشاعر بدقة وعرض نسبة الثقة.
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    st.markdown("""
    <div style="font-size:14px; line-height:1.9;">
        <span style="color:#22C55E; font-weight:800;">● POSITIVE (إيجابي):</span> رضا، سعادة، إعجاب.<br>
        <span style="color:#A3A3A3; font-weight:800;">● NEUTRAL (محايد):</span> وصف موضوعي بلا انحياز.<br>
        <span style="color:#E50914; font-weight:800;">● NEGATIVE (سلبي):</span> غضب، انتقاد، إحباط.
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# 8. RESULTS DASHBOARD (CINEMATIC VERDICT & ANALYTICS)
# ==============================================================================
if run_analysis:
    if not model_ready:
        st.warning("Please ensure `bert_sentiment_model` is available before running analysis.")
    elif not text_input.strip():
        st.warning("⚠️ Please enter some text first! • من فضلك أدخل نصاً أولاً.")
    else:
        with st.spinner("Analyzing emotional patterns... • جاري تحليل المشاعر..."):
            time.sleep(0.25)
            cleaned_text = light_clean(text_input)
            inputs = tokenizer(cleaned_text, return_tensors="pt", truncation=True, max_length=128)
            
            with torch.inference_mode():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                
            pred_id = int(torch.argmax(probs).item())
            raw_label = model.config.id2label.get(pred_id, LABELS[pred_id])
            if raw_label not in COLORS:
                raw_label = LABELS[pred_id]
                
            bilingual_title = LABELS_BILINGUAL.get(pred_id, raw_label)
            confidence_score = float(probs[pred_id]) * 100
            verdict_color = COLORS.get(raw_label, "#E50914")
            verdict_icon = EMOJI.get(raw_label, "🎬")

        st.write("")
        st.markdown('<div class="section-header" style="font-size:24px; margin-top:10px;"><span>📊</span> ANALYSIS REPORT • تقرير التحليل الذكي</div>', unsafe_allow_html=True)
        
        r_left, r_right = st.columns([1, 1.3], gap="large")
        
        with r_left:
            st.markdown(f"""
            <div class="verdict-box" style="border-color: {verdict_color}; box-shadow: 0 0 40px {verdict_color}33;">
                <div style="color:#A3A3A3; font-size:12px; letter-spacing:2px; font-weight:800; text-transform:uppercase;">
                    FINAL AI VERDICT • النتيجة النهائية
                </div>
                <div style="font-size:68px; margin:14px 0;">{verdict_icon}</div>
                <div style="font-size:32px; font-weight:900; color:{verdict_color}; letter-spacing:0.5px;">
                    {html.escape(bilingual_title)}
                </div>
                <div style="margin-top:14px; font-size:18px; color:#E5E5E5;">
                    Confidence Score • نسبة الثقة: <b style="color:{verdict_color}; font-size:22px;">{confidence_score:.1f}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with r_right:
            st.markdown('<div class="nf-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-header"><span>📈</span> PROBABILITY BREAKDOWN • توزيع الاحتمالات</div>', unsafe_allow_html=True)
            st.caption("Detailed confidence distribution across all 3 sentiment classes:")
            st.write("")

            for idx in range(3):
                lbl_en = model.config.id2label.get(idx, LABELS[idx])
                if lbl_en not in COLORS:
                    lbl_en = LABELS[idx]
                lbl_bi = LABELS_BILINGUAL.get(idx, lbl_en)
                score = float(probs[idx].item())
                
                st.markdown(f"**{EMOJI.get(lbl_en, '')} {lbl_bi}** — `{score * 100:.1f}%`")
                st.progress(score)

            st.write("")
            with st.expander("🔍 View Processed Input • عرض النص بعد التنظيف"):
                st.code(cleaned_text, language="text")
            st.markdown('</div>', unsafe_allow_html=True)