import json
import os
import pickle
import pandas as pd
from datetime import datetime
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from openai import OpenAI
import bcrypt
import time

# ============================================================
# Page setup
# ============================================================
st.set_page_config(
    page_title="OsteoBot",
    page_icon="logo.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    /* Hide Streamlit default chrome */
    #MainMenu, footer, header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Force light backgrounds and dark text everywhere */
    .stApp, .main, .block-container {
        background: #f5f7fa !important;
        color: #111827 !important;
    }
    
    /* "Press Enter to submit form" hint - default position */
    [data-testid="InputInstructions"] {
        position: relative !important;
        right: 10px !important;
        color: #6b7280 !important;
        font-size: 12px !important;
        font-style: italic !important;
    }

    /* On password fields (which have the eye icon), shift further left */
    .stTextInput:has(input[type="password"]) [data-testid="InputInstructions"] {
        right: 55px !important;
    }
    
    /* Override Chrome autofill dark background */
    input:-webkit-autofill,
    input:-webkit-autofill:hover,
    input:-webkit-autofill:focus {
        -webkit-box-shadow: 0 0 0 30px white inset !important;
        -webkit-text-fill-color: #111827 !important;
        caret-color: #111827 !important;
    }
    
    /* ============================================
       PREMIUM POLISH (visual only)
       ============================================ */

    /* Smooth font rendering */
    * {
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }

    /* Cards: softer layered shadows + smooth hover lift */
    [data-testid="stVerticalBlockBorderWrapper"] {
        transition: box-shadow 0.25s ease, transform 0.25s ease !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04),
                    0 8px 24px rgba(0,0,0,0.05) !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.08),
                    0 12px 32px rgba(0,0,0,0.08) !important;
        transform: translateY(-2px) !important;
    }

    /* Buttons: smooth lift + shadow on hover */
    .stButton button {
        transition: all 0.2s ease !important;
    }
    .stButton button[kind="primary"]:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 16px rgba(37,99,235,0.3) !important;
    }
    .stButton button[kind="secondary"]:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08) !important;
        border-color: #2563eb !important;
    }

    /* Inputs: soft glow ring on focus */
    .stTextInput input:focus,
    .stNumberInput input:focus,
    .stTextArea textarea:focus {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
        transition: box-shadow 0.2s ease, border-color 0.2s ease !important;
    }

    /* Smooth transitions on interactive elements */
    .stSelectbox div[data-baseweb="select"] > div,
    [data-testid="stFileUploader"] section {
        transition: all 0.2s ease !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #2563eb !important;
        background: #f0f6ff !important;
    }

    /* Tabs: smooth underline */
    .stTabs [data-baseweb="tab"] {
        transition: color 0.2s ease !important;
    }
    
    /* ============================================
       GRADIENT ACCENTS
       ============================================ */

    /* Gradient text for OsteoBot logo and main headings */
    .osteo-logo,
    [data-testid="stMarkdownContainer"] h1 {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
        -webkit-background-clip: text !important;
        background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        color: transparent !important;
    }
    
    /* ============================================
       SUCCESS ANIMATION
       ============================================ */
    @keyframes pop-in {
        0% { transform: scale(0); opacity: 0; }
        60% { transform: scale(1.15); opacity: 1; }
        100% { transform: scale(1); opacity: 1; }
    }
    @keyframes fade-up {
        0% { transform: translateY(10px); opacity: 0; }
        100% { transform: translateY(0); opacity: 1; }
    }
    .success-circle {
        width: 90px; height: 90px; border-radius: 50%;
        background: linear-gradient(135deg, #10b981, #059669);
        display: flex; align-items: center; justify-content: center;
        margin: 0 auto 16px; animation: pop-in 0.5s ease;
        box-shadow: 0 8px 24px rgba(16,185,129,0.35);
    }
    .success-check {
        color: white; font-size: 46px; font-weight: 800; line-height: 1;
    }
    .success-text {
        animation: fade-up 0.5s ease 0.2s both;
    }

    h1, h2, h3, h4, h5, h6, p, span, div, label {
        color: #111827 !important;
    }

    .stCaption, [data-testid="stCaptionContainer"] {
        color: #6b7280 !important;
    }

    .block-container {
        padding-top: 0.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1300px;
    }

    /* ===== Form inputs - white background, dark text ===== */
    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea {
        background-color: white !important;
        color: #111827 !important;
        border: 1px solid #d1d5db !important;
        border-radius: 8px !important;
    }

    /* Selectbox / Dropdown - the closed state */
    .stSelectbox div[data-baseweb="select"] > div {
        background-color: white !important;
        color: #111827 !important;
        border: 1px solid #d1d5db !important;
        border-radius: 8px !important;
    }
    .stSelectbox div[data-baseweb="select"] span {
        color: #111827 !important;
    }

    /* Dropdown options popup (the menu that appears) */
    div[data-baseweb="popover"] {
        background-color: white !important;
    }
    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] li div,
    div[data-baseweb="popover"] ul {
        background-color: white !important;
        color: #111827 !important;
    }
    div[data-baseweb="popover"] li:hover {
        background-color: #f3f4f6 !important;
    }

    /* Number input +/- buttons */
    .stNumberInput button {
        background-color: white !important;
        color: #111827 !important;
        border: 1px solid #d1d5db !important;
    }

    /* Form labels */
    .stTextInput label, .stNumberInput label,
    .stSelectbox label, .stRadio label,
    .stCheckbox label, .stSlider label,
    .stSelectSlider label, .stFileUploader label {
        color: #374151 !important;
        font-weight: 500 !important;
    }

    .stRadio div[role="radiogroup"] label p {
        color: #111827 !important;
    }

    /* ===== Checkboxes - white box with blue check when ticked ===== */
    .stCheckbox label p {
        color: #111827 !important;
    }
    /* Unchecked checkbox */
    .stCheckbox [data-baseweb="checkbox"] [role="checkbox"] {
        background-color: white !important;
        border: 2px solid #d1d5db !important;
        border-radius: 4px !important;
    }
    /* Checked checkbox */
    .stCheckbox [data-baseweb="checkbox"] [role="checkbox"][aria-checked="true"] {
        background-color: #2563eb !important;
        border-color: #2563eb !important;
    }

    /* ===== Radio buttons - clean circles ===== */
    .stRadio [role="radio"] {
        border: 2px solid #d1d5db !important;
        background-color: white !important;
    }
    .stRadio [role="radio"][aria-checked="true"] {
        border-color: #2563eb !important;
        background-color: #2563eb !important;
    }

    /* ===== Sliders - blue theme ===== */
    .stSlider [data-baseweb="slider"] [role="slider"] {
        background-color: #2563eb !important;
        border-color: #2563eb !important;
    }
    .stSlider [data-baseweb="slider"] > div > div > div {
        background-color: #2563eb !important;
    }
    /* SelectSlider too */
    .stSelectSlider [data-baseweb="slider"] [role="slider"] {
        background-color: #2563eb !important;
        border-color: #2563eb !important;
    }
    .stSelectSlider [data-baseweb="slider"] > div > div > div {
        background-color: #2563eb !important;
    }

    /* Bordered containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: white !important;
        border-radius: 16px !important;
        border: 1px solid #e5e7eb !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: transparent !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: #6b7280 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #2563eb !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #2563eb !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: white !important;
    }
    [data-testid="stFileUploader"] section {
        background: #f9fafb !important;
        border: 2px dashed #d1d5db !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploader"] section small {
        color: #6b7280 !important;
    }
    [data-testid="stFileUploader"] button {
        background: white !important;
        color: #374151 !important;
        border: 1px solid #d1d5db !important;
    }

    /* Buttons */
    .stButton button {
        border-radius: 10px !important;
        font-weight: 500 !important;
    }
    .stButton button[kind="primary"],
    .stButton > button[kind="primary"],
    button[kind="primary"] {
        background: #2563eb !important;
        background-color: #2563eb !important;
        color: white !important;
        border: none !important;
    }
    .stButton button[kind="primary"]:hover {
        background: #1d4ed8 !important;
        background-color: #1d4ed8 !important;
    }
    .stButton button[kind="primary"] p {
        color: white !important;
    }
    .stButton button[kind="secondary"],
    .stDownloadButton button[kind="secondary"],
    [data-testid="stDownloadButton"] button[kind="secondary"] {
        background: white !important;
        color: #374151 !important;
        border: 1px solid #d1d5db !important;
    }
    .stButton button[kind="secondary"] p,
    .stDownloadButton button[kind="secondary"] p,
    [data-testid="stDownloadButton"] button[kind="secondary"] p {
        color: #374151 !important;
    }
    .stDownloadButton button,
    [data-testid="stDownloadButton"] button {
        border-radius: 10px !important;
        font-weight: 500 !important;
    }

    .section-title {
        font-size: 18px;
        font-weight: 700;
        color: #111827 !important;
        margin-bottom: 12px;
    }

    /* Metric card */
    .metric-card {
        background: white;
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 14px;
        border: 1px solid #f3f4f6;
    }
    .metric-content {flex: 1;}
    .metric-label {color: #6b7280 !important; font-size: 13px;}
    .metric-value {font-size: 22px; font-weight: 700; color: #111827 !important;}

    /* Badges */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-low {background: #d1fae5 !important; color: #047857 !important;}
    .badge-medium {background: #fef3c7 !important; color: #b45309 !important;}
    .badge-high {background: #fee2e2 !important; color: #b91c1c !important;}
    .badge-warning {background: #fef3c7 !important; color: #b45309 !important;}

    /* Login wrapper */
    .login-wrapper {
    max-width: 420px;
    margin: 10px auto 0 auto;
    }

    /* Profile pic */
    .profile-pic {
        width: 80px;
        height: 80px;
        border-radius: 50%;
        background: linear-gradient(135deg, #60a5fa, #2563eb);
        color: white !important;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 32px;
        font-weight: 700;
        margin: 0 auto 12px;
    }

    /* Recommendations */
    .rec-list {list-style: none; padding: 0; margin: 0;}
    .rec-list li {
        padding: 8px 0 8px 22px;
        position: relative;
        color: #374151 !important;
        line-height: 1.5;
    }
    .rec-list li:before {
        content: "•";
        color: #2563eb;
        font-size: 22px;
        position: absolute;
        left: 4px;
        top: 4px;
    }

    .osteo-logo {
        font-size: 24px;
        font-weight: 700;
        color: #2563eb !important;
    }
    
    /* ============================================
       SUCCESS MODAL OVERLAY
       ============================================ */
    .success-overlay {
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background: rgba(15, 23, 42, 0.45);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        z-index: 99999;
        display: flex;
        align-items: center;
        justify-content: center;
        animation: overlay-in 0.3s ease;
    }
    @keyframes overlay-in {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    .success-modal {
        background: white;
        border-radius: 24px;
        padding: 48px 56px;
        text-align: center;
        box-shadow: 0 25px 60px rgba(0,0,0,0.3);
        animation: modal-pop 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        max-width: 420px;
    }
    @keyframes modal-pop {
        0% { transform: scale(0.8) translateY(20px); opacity: 0; }
        100% { transform: scale(1) translateY(0); opacity: 1; }
    }
    .modal-spinner {
        width: 40px; height: 40px; margin: 20px auto 0;
        border: 4px solid #e5e7eb;
        border-top-color: #2563eb;
        border-radius: 50%;
        animation: spin 0.8s linear infinite;
    }
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
    
    /* Smooth fade-in for page content (masks rerun snap) */
    .main .block-container {
        animation: page-fade-in 0.4s ease;
    }
    @keyframes page-fade-in {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    /* Uploaded file chip - force light background + readable text */
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploader"] li,
    [data-testid="stFileUploaderDeleteBtn"] {
        background: #f1f5f9 !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploader"] li *,
    [data-testid="stFileUploader"] small {
        color: #111827 !important;
        fill: #111827 !important;
    }
    
</style>
""", unsafe_allow_html=True)


# ============================================================
# X-ray model (PyTorch ResNet18)
# ============================================================
KL_LABELS = {
    0: "Normal",
    1: "Doubtful",
    2: "Mild",
    3: "Moderate",
    4: "Severe",
}
KL_DESCRIPTIONS = {
    0: "No radiographic features of osteoarthritis.",
    1: "Doubtful narrowing of joint space and possible osteophytic lipping.",
    2: "Definite osteophytes and possible joint space narrowing. Mild OA.",
    3: "Moderate osteophytes, definite joint space narrowing, some sclerosis.",
    4: "Large osteophytes, marked joint space narrowing, severe sclerosis.",
}

xray_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


@st.cache_resource
def load_xray_model():
    if not os.path.exists("xray_model.pth"):
        return None
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 5)
    state_dict = torch.load("xray_model.pth", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_xray(uploaded_file):
    model = load_xray_model()
    if model is None:
        return None
    img = Image.open(uploaded_file).convert("RGB")
    img_tensor = xray_transforms(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0].numpy()
    grade = int(probs.argmax())
    confidence = float(probs[grade])
    return grade, confidence, probs


# ============================================================
# Risk model (scikit-learn Random Forest)
# ============================================================
@st.cache_resource
def load_risk_model():
    if not os.path.exists("risk_model.pkl"):
        return None
    with open("risk_model.pkl", "rb") as f:
        return pickle.load(f)


def predict_risk(age, bmi, sex, pain_level, stiffness, crepitus,
                 swelling, injury, family, physical_job, activity):
    model = load_risk_model()
    if model is None:
        return None
    activity_map = {"Sedentary": 0, "Light": 1, "Moderate": 2, "Active": 3}
    features = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "sex_female": 1 if sex == "Female" else 0,
        "knee_pain": pain_level,
        "morning_stiffness": int(stiffness),
        "crepitus": int(crepitus),
        "swelling": int(swelling),
        "previous_injury": int(injury),
        "family_history": int(family),
        "physical_job": int(physical_job),
        "activity_level": activity_map[activity],
    }])
    prediction = int(model.predict(features)[0])
    label_map = {0: "Low", 1: "Medium", 2: "High"}
    return label_map[prediction]


# ============================================================
# User database (file-based)
# ============================================================
USERS_FILE = "users.json"


def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE) as f:
        return json.load(f)


def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

# ============================================================
# Educational content (file-based)
# ============================================================
EDUCATION_FILE = "education.json"


def load_education():
    if not os.path.exists(EDUCATION_FILE):
        # Starter content
        default = [
            
            {
                "title": "Osteoarthritis - Mayo Clinic",
                "description": "Trusted medical reference covering symptoms, diagnosis, and treatment options.",
                "url": "https://www.mayoclinic.org/diseases-conditions/osteoarthritis/symptoms-causes/syc-20351925",
                "type": "Article",
            },
        ]
        save_education(default)
        return default
    with open(EDUCATION_FILE) as f:
        return json.load(f)


def save_education(items):
    with open(EDUCATION_FILE, "w") as f:
        json.dump(items, f, indent=2)

# ============================================================
# Backup audit log (file-based)
# ============================================================
BACKUP_LOG_FILE = "backup_log.json"


def append_backup_log(admin_user, backup_file, backup_type, restore_status="—"):
    log = []
    if os.path.exists(BACKUP_LOG_FILE):
        try:
            with open(BACKUP_LOG_FILE) as f:
                log = json.load(f)
        except Exception:
            log = []
    log.append({
        "admin_user_id": admin_user,
        "backup_file": backup_file,
        "backup_type": backup_type,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "restore_status": restore_status,
    })
    with open(BACKUP_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

def save_chat_message(user_msg, bot_reply):
    users = load_users()
    u = users.get(st.session_state.username)
    if u is None:
        return
    u.setdefault("chat_history", []).append({
        "sender_role": "user",
        "message_text": user_msg,
        "response_text": bot_reply,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    users[st.session_state.username] = u
    save_users(users)
    st.session_state.user_data = u

EXPORT_LOG_FILE = "export_log.json"


def append_export_log(username, export_type):
    log = []
    if os.path.exists(EXPORT_LOG_FILE):
        try:
            with open(EXPORT_LOG_FILE) as f:
                log = json.load(f)
        except Exception:
            log = []
    log.append({
        "user_id": username,
        "export_type": export_type,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    with open(EXPORT_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

def hash_password(pw: str) -> str:
    # bcrypt generates its own salt and returns a hash string
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def check_password(pw: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode(), hashed.encode())
    except Exception:
        return False


def signup(username, password, full_name, age):
    users = load_users()
    if username in users:
        return False, "Username already exists"
    users[username] = {
        "password": hash_password(password),
        "full_name": full_name,
        "age": age,
        "created_at": datetime.now().isoformat(),
        "assessments": [],
    }
    save_users(users)
    return True, "Account created"


def login(username, password):
    users = load_users()
    user = users.get(username)
    if not user:
        return False, "User not found"
    if not check_password(password, user["password"]):
        return False, "Wrong password"
    return True, user

# ============================================================
# Ensure admin account exists
# ============================================================
def ensure_admin():
    users = load_users()
    if "admin" not in users:
        users["admin"] = {
            "password": hash_password("admin123"),
            "full_name": "System Administrator",
            "age": 0,
            "created_at": datetime.now().isoformat(),
            "assessments": [],
            "is_admin": True,
        }
        save_users(users)


ensure_admin()

# ============================================================
# Session state
# ============================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = None
if "page" not in st.session_state:
    st.session_state.page = "home"
if "user_data" not in st.session_state:
    st.session_state.user_data = None
if "show_auth" not in st.session_state:
    st.session_state.show_auth = False
if "login_attempts" not in st.session_state:
    st.session_state.login_attempts = {}   # username -> count
if "lockout_until" not in st.session_state:
    st.session_state.lockout_until = {}     # username -> unlock timestamp


# ============================================================
# LANDING PAGE (before login)
# ============================================================
def render_landing_page():
    nav_col1, nav_col2, nav_col3 = st.columns([2, 4, 1])
    with nav_col1:
        st.markdown(
            '<div style="font-size:28px;font-weight:700;color:#2563eb;'
            'padding-top:8px;">OsteoBot</div>',
            unsafe_allow_html=True,
        )
    with nav_col3:
        if st.button("Get Started", type="primary", use_container_width=True,
                     key="nav_cta"):
            st.session_state.show_auth = True
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="background:#f8fafc;
                    border:1px solid #e2e8f0;
                    border-radius:24px;
                    padding:70px 40px;
                    text-align:center;
                    margin-bottom:32px;
                    box-shadow:0 4px 20px rgba(0,0,0,0.03);">
            <div style="display:inline-block;
                        background:#dbeafe;
                        padding:6px 14px;border-radius:999px;
                        font-size:12px;font-weight:700;
                        letter-spacing:1.5px;margin-bottom:24px;">
                <span style="color:#1e40af !important;">
                    TRUSTED HEALTHCARE AI
                </span>
            </div>
            <h1 style="font-size:60px;font-weight:800;
                       line-height:1.15;margin:0 0 20px 0;letter-spacing:-1px;">
                <span style="color:#0f172a !important;">Your knees deserve</span>
                <span style="color:#2563eb !important;"> smarter care.</span>
            </h1>
            <p style="font-size:18px;line-height:1.7;
                      max-width:620px;margin:0 auto 32px auto;
                      text-align:justify;text-align-last:center;">
                <span style="color:#475569 !important;">
                    Detect early signs of knee osteoarthritis, assess your
                    risk, and receive personalized prevention guidance powered
                    by machine learning analysis of your symptoms and X-rays.
                </span>
            </p>
            <div style="display:inline-flex;gap:32px;flex-wrap:wrap;
                        justify-content:center;font-size:14px;">
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="display:inline-flex;align-items:center;
                                 justify-content:center;
                                 width:22px;height:22px;border-radius:50%;
                                 background:#10b981;">
                        <span style="color:white !important;font-weight:800;
                                     font-size:13px;line-height:1;">&check;</span>
                    </span>
                    <span style="color:#475569 !important;">
                        Built on clinical guidelines
                    </span>
                </div>
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="display:inline-flex;align-items:center;
                                 justify-content:center;
                                 width:22px;height:22px;border-radius:50%;
                                 background:#10b981;">
                        <span style="color:white !important;font-weight:800;
                                     font-size:13px;line-height:1;">&check;</span>
                    </span>
                    <span style="color:#475569 !important;">
                        Private and secure
                    </span>
                </div>
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="display:inline-flex;align-items:center;
                                 justify-content:center;
                                 width:22px;height:22px;border-radius:50%;
                                 background:#10b981;">
                        <span style="color:white !important;font-weight:800;
                                     font-size:13px;line-height:1;">&check;</span>
                    </span>
                    <span style="color:#475569 !important;">
                        2-minute assessment
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_l, cta_c, cta_r = st.columns([2, 1, 2])
    with cta_c:
        if st.button("Start Free Assessment", type="primary",
                     use_container_width=True, key="cta_hero"):
            st.session_state.show_auth = True
            st.rerun()

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="
            background: white;
            border-radius: 16px;
            padding: 30px;
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
            margin-bottom: 40px;
        ">
            <div>
                <div style="font-size:32px;font-weight:800;color:#2563eb;">365M+</div>
                <div style="color:#6b7280;font-size:14px;">People affected globally</div>
            </div>
            <div>
                <div style="font-size:32px;font-weight:800;color:#2563eb;">5</div>
                <div style="color:#6b7280;font-size:14px;">KL severity grades</div>
            </div>
            <div>
                <div style="font-size:32px;font-weight:800;color:#2563eb;">11</div>
                <div style="color:#6b7280;font-size:14px;">Risk factors analyzed</div>
            </div>
            <div>
                <div style="font-size:32px;font-weight:800;color:#2563eb;">24/7</div>
                <div style="color:#6b7280;font-size:14px;">Available anytime</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_text, col_visual = st.columns([1, 1])

    with col_text:
        st.markdown(
            """
            <div style="padding-top: 20px;">
                <div style="color:#2563eb;font-weight:600;font-size:13px;
                            letter-spacing:1.5px;margin-bottom:12px;">
                    WHAT IS KNEE OSTEOARTHRITIS?
                </div>
                <h2 style="font-size:36px;font-weight:800;color:#111827;
                           line-height:1.2;margin-bottom:16px;">
                    A silent condition affecting millions worldwide
                </h2>
                <p style="color:#4b5563;font-size:16px;line-height:1.7;
                          margin-bottom:16px;">
                    Knee osteoarthritis (KOA) is a degenerative joint disease where
                    the cartilage cushioning the knee joints gradually wears down,
                    causing pain, stiffness, and reduced mobility.
                </p>
                <p style="color:#4b5563;font-size:16px;line-height:1.7;">
                    Early detection and prevention are critical. Most patients
                    only realize they have KOA when it has already reached
                    moderate or severe stages - by then, treatment options are
                    far more limited.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_visual:
        st.markdown(
            """
            <div style="background:linear-gradient(135deg,#dbeafe,#ede9fe);
                        border-radius:24px;padding:60px 40px;text-align:center;
                        height:100%;display:flex;align-items:center;
                        justify-content:center;">
                <div>
                    <div style="font-size:64px;font-weight:800;color:#2563eb;
                                margin-bottom:8px;">1 in 4</div>
                    <div style="font-size:20px;color:#1e40af;font-weight:600;
                                margin-bottom:16px;">
                        adults over 55 have KOA
                    </div>
                    <div style="color:#4b5563;font-size:15px;line-height:1.6;
                                max-width:300px;margin:0 auto;">
                        Yet most cases go undetected until severe symptoms appear.
                        Early action makes all the difference.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="text-align:center;margin-bottom:40px;">
            <div style="color:#2563eb;font-weight:600;font-size:13px;
                        letter-spacing:1.5px;margin-bottom:12px;">
                HOW IT WORKS
            </div>
            <h2 style="font-size:36px;font-weight:800;color:#111827;
                       margin-bottom:12px;">
                Three steps to better knee health
            </h2>
            <p style="color:#6b7280;font-size:16px;max-width:600px;
                      margin:0 auto;">
                A complete preventive workflow combining symptom analysis,
                X-ray imaging, and AI-driven recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown(
            """
            <div style="background:white;border-radius:20px;padding:32px;
                        box-shadow:0 2px 12px rgba(0,0,0,0.06);height:100%;
                        border-top:4px solid #2563eb;">
                <div style="font-size:42px;font-weight:800;color:#2563eb;
                            margin-bottom:16px;">01</div>
                <h3 style="font-size:20px;font-weight:700;color:#111827;
                           margin-bottom:12px;">Symptom Assessment</h3>
                <p style="color:#6b7280;font-size:15px;line-height:1.6;">
                    Answer questions about your symptoms, lifestyle, and
                    medical history. Our ML model analyzes 11 risk factors to
                    give you a personalized risk score.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with f2:
        st.markdown(
            """
            <div style="background:white;border-radius:20px;padding:32px;
                        box-shadow:0 2px 12px rgba(0,0,0,0.06);height:100%;
                        border-top:4px solid #10b981;">
                <div style="font-size:42px;font-weight:800;color:#10b981;
                            margin-bottom:16px;">02</div>
                <h3 style="font-size:20px;font-weight:700;color:#111827;
                           margin-bottom:12px;">X-Ray Analysis</h3>
                <p style="color:#6b7280;font-size:15px;line-height:1.6;">
                    Upload a knee X-ray and our deep learning model grades
                    severity on the Kellgren-Lawrence scale (0-4),
                    the gold standard used by radiologists worldwide.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with f3:
        st.markdown(
            """
            <div style="background:white;border-radius:20px;padding:32px;
                        box-shadow:0 2px 12px rgba(0,0,0,0.06);height:100%;
                        border-top:4px solid #f59e0b;">
                <div style="font-size:42px;font-weight:800;color:#f59e0b;
                            margin-bottom:16px;">03</div>
                <h3 style="font-size:20px;font-weight:700;color:#111827;
                           margin-bottom:12px;">AI Chatbot Guidance</h3>
                <p style="color:#6b7280;font-size:15px;line-height:1.6;">
                    Chat with OsteoBot for instant answers about prevention,
                    exercises, diet, and when to see a specialist.
                    All advice is based on clinical guidelines.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)


    st.markdown(
        """
        <div style="text-align:center;color:#9ca3af;font-size:13px;
                    padding:30px 0;margin-top:40px;border-top:1px solid #e5e7eb;">
            OsteoBot &copy; 2026 &middot; Academic project by Mohammed Furqan
            &middot; Middle East College, Muscat<br>
            <em>For educational purposes only.
            Not a substitute for medical diagnosis.</em>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# AUTH FORM
# ============================================================
def render_auth_form():
    back_col, _ = st.columns([1, 8])
    with back_col:
        if st.button("← Back", key="back_home"):
            st.session_state.show_auth = False
            st.rerun()

    st.markdown('<div class="login-wrapper">', unsafe_allow_html=True)

    st.markdown(
        '<div style="text-align:center;margin-bottom:16px;">'
        '<div class="osteo-logo" style="font-size:32px;margin-bottom:2px;">'
        'OsteoBot</div>'
        '<div style="color:#6b7280;font-size:13px;">'
        'AI-powered knee health assessment</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        tab_login, tab_signup = st.tabs(["Log In", "Sign Up"])

        with tab_login:
            with st.form("login_form"):
                u = st.text_input("Username", placeholder="your_username")
                p = st.text_input("Password", type="password",
                                  placeholder="Enter your password")
                submitted = st.form_submit_button(
                    "Log In", type="primary", use_container_width=True
                )
                if submitted:
                    now = time.time()
                    if not u or not p:
                        st.error("Please fill in both fields")
                    # Check if THIS username is locked
                    elif now < st.session_state.lockout_until.get(u, 0):
                        wait = int(st.session_state.lockout_until[u] - now) + 1
                        st.error(f"🔒 '{u}' is locked. "
                                 f"Try again in {wait} seconds.")
                    else:
                        ok, result = login(u, p)
                        if ok:
                            # Success - clear this user's attempts
                            st.session_state.login_attempts.pop(u, None)
                            st.session_state.lockout_until.pop(u, None)
                            st.session_state.logged_in = True
                            st.session_state.username = u
                            st.session_state.user_data = result
                            if result.get("is_admin"):
                                st.session_state.page = "admin"
                            st.rerun()
                        else:
                            # Failed - increment THIS user's attempts
                            attempts = st.session_state.login_attempts.get(u, 0) + 1
                            st.session_state.login_attempts[u] = attempts
                            attempts_left = 3 - attempts
                            if attempts >= 3:
                                st.session_state.lockout_until[u] = now + 30
                                st.session_state.login_attempts[u] = 0
                                st.error(f"Too many failed attempts for '{u}'. "
                                         f"Locked for 30 seconds.")
                            else:
                                st.error(f"{result}. "
                                         f"{attempts_left} attempts remaining.")

        with tab_signup:
            with st.form("signup_form"):
                full_name = st.text_input("Full Name",
                                          placeholder="Mohammed Furqan")
                u = st.text_input("Username", placeholder="furqan",
                                  key="signup_u")
                age = st.number_input("Age", 18, 90, 25)
                p = st.text_input("Password", type="password", key="signup_p")
                p2 = st.text_input("Confirm Password", type="password")
                submitted = st.form_submit_button(
                    "Create Account", type="primary",
                    use_container_width=True
                )
                if submitted:
                    if not all([full_name, u, p, p2]):
                        st.error("Please fill all fields")
                    elif p != p2:
                        st.error("Passwords don't match")
                    elif len(p) < 4:
                        st.error("Password must be at least 4 characters")
                    else:
                        ok, msg = signup(u, p, full_name, age)
                        if ok:
                            st.success(msg + ". Please log in.")
                        else:
                            st.error(msg)

    st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# HEADER (after login)
# ============================================================
def render_header():
    is_admin = st.session_state.user_data.get("is_admin", False)

    if is_admin:
        col1, col2, col3 = st.columns([5, 1, 1])
        with col1:
            st.markdown(
                '<div style="font-size:26px;font-weight:700;color:#2563eb;'
                'padding-top:8px;">OsteoBot <span style="font-size:14px;'
                'color:#6b7280;">Admin</span></div>',
                unsafe_allow_html=True,
            )
        with col2:
            if st.button("Admin Panel", use_container_width=True,
                         type="primary", key="nav_admin"):
                st.session_state.page = "admin"
                st.rerun()
        with col3:
            if st.button("Log Out", use_container_width=True,
                         key="nav_logout"):
                st.session_state.logged_in = False
                st.session_state.username = None
                st.session_state.user_data = None
                st.session_state.page = "home"
                st.rerun()
    else:
        col1, col2, col3, col4, col5, col6 = st.columns([3, 1, 1, 1, 1, 1])
        with col1:
            st.markdown(
                '<div style="font-size:26px;font-weight:700;color:#2563eb;'
                'padding-top:8px;">OsteoBot</div>',
                unsafe_allow_html=True,
            )
        with col2:
            if st.button("Home", use_container_width=True,
                         type="primary" if st.session_state.page == "home"
                         else "secondary", key="nav_home"):
                st.session_state.page = "home"
                st.rerun()
        with col3:
            if st.button("Dashboard", use_container_width=True,
                         type="primary" if st.session_state.page == "dashboard"
                         else "secondary", key="nav_dashboard"):
                st.session_state.page = "dashboard"
                st.rerun()
        with col4:
            if st.button("Learn", use_container_width=True,
                         type="primary" if st.session_state.page == "learn"
                         else "secondary", key="nav_learn"):
                st.session_state.page = "learn"
                st.rerun()
        with col5:
            if st.button("Chatbot", use_container_width=True,
                         type="primary" if st.session_state.page == "chatbot"
                         else "secondary", key="nav_chatbot"):
                st.session_state.page = "chatbot"
                st.rerun()
        with col6:
            if st.button("Log Out", use_container_width=True,
                         key="nav_logout"):
                st.session_state.logged_in = False
                st.session_state.username = None
                st.session_state.user_data = None
                st.session_state.page = "home"
                st.rerun()

    st.markdown(
        '<div style="height:1px;background:#e5e7eb;margin:8px 0;"></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# HOME PAGE (logged in - assessment form)
# ============================================================
# Fragment: Pain level dots — only re-runs this section on click
@st.fragment
def render_pain_dots():
    st.markdown(
        f'<div style="font-size:13px;color:#374151;font-weight:500;'
        f'margin-bottom:6px;">Knee pain level: '
        f'<span style="color:#2563eb;font-weight:700;">'
        f'{st.session_state.form_pain_level}/10</span></div>',
        unsafe_allow_html=True,
    )

    pain_cols = st.columns(11)
    for i in range(11):
        is_selected = (i == st.session_state.form_pain_level)
        with pain_cols[i]:
            if st.button(
                str(i),
                key=f"pain_{i}",
                use_container_width=True,
                type="primary" if is_selected else "secondary",
            ):
                st.session_state.form_pain_level = i
                st.rerun(scope="fragment")

    level_labels = {
        0: ("None", "#10b981"), 1: ("Very mild", "#10b981"),
        2: ("Mild", "#84cc16"), 3: ("Mild", "#84cc16"),
        4: ("Moderate", "#f59e0b"), 5: ("Moderate", "#f59e0b"),
        6: ("Strong", "#f97316"), 7: ("Strong", "#f97316"),
        8: ("Severe", "#ef4444"), 9: ("Severe", "#ef4444"),
        10: ("Worst", "#ef4444"),
    }
    cur_label, cur_color = level_labels[st.session_state.form_pain_level]
    st.markdown(
        f'<div style="font-size:11px;color:#6b7280;text-align:center;'
        f'margin-top:-4px;margin-bottom:8px;">'
        f'<span style="color:{cur_color};font-weight:600;">'
        f'{cur_label}</span></div>',
        unsafe_allow_html=True,
    )


# Fragment: Symptom toggle cards — only re-runs this section on click
@st.fragment
def render_symptom_cards():
    st.markdown(
        '<div style="font-size:13px;color:#374151;font-weight:500;'
        'margin:8px 0 6px 0;">Symptoms (tap all that apply)</div>',
        unsafe_allow_html=True,
    )

    symptom_defs = [
        ("stiffness", "Morning Stiffness"),
        ("crepitus", "Clicking/Grinding"),
        ("swelling", "Swelling"),
        ("injury", "Previous Injury"),
        ("family", "Family History"),
        ("physical_job", "Physical Job"),
    ]

    srow1 = st.columns(3)
    srow2 = st.columns(3)
    rows = [srow1, srow2]
    for idx, (key, label) in enumerate(symptom_defs):
        row = rows[idx // 3]
        col = row[idx % 3]
        is_on = st.session_state.form_symptoms.get(key, False)
        with col:
            if st.button(
                label,
                key=f"sym_{key}",
                use_container_width=True,
                type="primary" if is_on else "secondary",
            ):
                st.session_state.form_symptoms[key] = not is_on
                st.rerun(scope="fragment")


def render_home():
    user = st.session_state.user_data
    full_name = user["full_name"]
    first_name = full_name.split()[0]
    assessments = user.get("assessments", [])

    # Show success modal overlay if just submitted
    if st.session_state.get("show_success"):
        st.session_state.show_success = False
        st.session_state.page = "dashboard"
        st.markdown(
            '<div class="success-overlay">'
            '<div class="success-modal">'
            '<div class="success-circle">'
            '<span class="success-check">&check;</span>'
            '</div>'
            '<div class="success-text">'
            '<div style="font-size:24px;font-weight:800;color:#0f172a;">'
            'Assessment Complete!</div>'
            '<div style="font-size:14px;color:#6b7280;margin-top:8px;">'
            'Your results have been analyzed.<br>'
            'Redirecting to your dashboard...</div>'
            '</div>'
            '<div class="modal-spinner"></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        time.sleep(3)
        st.rerun()
        return

    # Initialize session state for stateful form elements
    if "form_pain_level" not in st.session_state:
        st.session_state.form_pain_level = 2
    if "form_symptoms" not in st.session_state:
        st.session_state.form_symptoms = {
            "stiffness": False, "crepitus": False, "swelling": False,
            "injury": False, "family": False, "physical_job": False,
        }
    if "show_success" not in st.session_state:          
        st.session_state.show_success = False

    # Header (compact)
    st.markdown(
        f'<div style="margin:0 0 16px 0;">'
        f'<div style="font-size:30px;font-weight:800;color:#0f172a;'
        f'line-height:1.1;margin-bottom:4px;">Welcome, {first_name}</div>'
        f'<div style="font-size:13px;color:#6b7280;">'
        f'Complete the assessment for an AI-powered knee osteoarthritis '
        f'risk evaluation.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Main two-column layout
    col_left, col_right = st.columns([2.3, 1])

    # ====================== LEFT: FORM ======================
    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size:17px;font-weight:700;color:#0f172a;'
                'margin-bottom:2px;">Assessment Form</div>'
                '<div style="font-size:12px;color:#6b7280;margin-bottom:8px;">'
                'Fill in the details below for the AI analysis.</div>',
                unsafe_allow_html=True,
            )

            # ----- Section: Personal Info -----
            st.markdown(
                '<div style="font-size:11px;color:#2563eb;font-weight:700;'
                'text-transform:uppercase;letter-spacing:1.5px;'
                'margin:14px 0 8px 0;border-left:3px solid #2563eb;'
                'padding-left:8px;">Personal Info</div>',
                unsafe_allow_html=True,
            )

            pcol1, pcol2 = st.columns(2)
            with pcol1:
                age = st.number_input("Age", 18, 90, user["age"], key="frm_age")
            with pcol2:
                sex = st.radio("Gender", ["Male", "Female"], horizontal=True,
                               key="frm_sex")

            # ----- Section: Body Metrics -----
            st.markdown(
                '<div style="font-size:11px;color:#2563eb;font-weight:700;'
                'text-transform:uppercase;letter-spacing:1.5px;'
                'margin:14px 0 8px 0;border-left:3px solid #2563eb;'
                'padding-left:8px;">Body Metrics</div>',
                unsafe_allow_html=True,
            )

            bcol1, bcol2 = st.columns(2)
            with bcol1:
                height_cm = st.number_input("Height (cm)", 120, 220, 170,
                                            key="frm_height")
            with bcol2:
                weight_kg = st.number_input("Weight (kg)", 35, 180, 75,
                                            key="frm_weight")

            # ----- Section: Pain & Symptoms -----
            st.markdown(
                '<div style="font-size:11px;color:#2563eb;font-weight:700;'
                'text-transform:uppercase;letter-spacing:1.5px;'
                'margin:14px 0 8px 0;border-left:3px solid #2563eb;'
                'padding-left:8px;">Pain &amp; Symptoms</div>',
                unsafe_allow_html=True,
            )

            pain_freq = st.selectbox(
                "Joint Pain Frequency",
                ["Never", "Rarely", "Occasionally", "Often", "Always"],
                key="frm_pain_freq",
            )

            # === FRAGMENTS: only re-run themselves, not the whole page ===
            render_pain_dots()
            render_symptom_cards()

            # ----- Section: Lifestyle & X-Ray -----
            st.markdown(
                '<div style="font-size:11px;color:#2563eb;font-weight:700;'
                'text-transform:uppercase;letter-spacing:1.5px;'
                'margin:14px 0 8px 0;border-left:3px solid #2563eb;'
                'padding-left:8px;">Lifestyle &amp; X-Ray</div>',
                unsafe_allow_html=True,
            )

            lcol1, lcol2 = st.columns(2)
            with lcol1:
                activity = st.select_slider(
                    "Activity level",
                    ["Sedentary", "Light", "Moderate", "Active"],
                    value="Light",
                    key="frm_activity",
                )
            with lcol2:
                xray = st.file_uploader(
                    "Knee X-ray (optional)",
                    type=["png", "jpg", "jpeg"],
                    key="frm_xray",
                )

            # ----- Submit -----
            st.markdown("<div style='height:6px;'></div>",
                        unsafe_allow_html=True)
            submit = st.button(
                "Submit Assessment",
                type="primary",
                use_container_width=True,
                key="frm_submit",
            )

        # ----- Handle submit -----
        if submit:
            pain_level = st.session_state.form_pain_level
            syms = st.session_state.form_symptoms
            stiffness = syms["stiffness"]
            crepitus = syms["crepitus"]
            swelling = syms["swelling"]
            injury = syms["injury"]
            family = syms["family"]
            physical_job = syms["physical_job"]

            bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)

            risk = predict_risk(
                age, bmi, sex, pain_level, stiffness, crepitus, swelling,
                injury, family, physical_job, activity
            )
            if risk is None:
                score = (
                    pain_level * 0.4 + (bmi - 22) * 0.3
                    + sum([stiffness, crepitus, swelling, injury,
                           family, physical_job]) * 0.5
                    + max(0, age - 45) * 0.04
                )
                risk = "Low" if score < 3 else ("Medium" if score < 6 else "High")

            stage_map = {"Low": 0, "Medium": 2, "High": 3}
            stage = stage_map[risk]

            xray_grade = None
            xray_conf = None
            xray_label = None
            if xray is not None:
                try:
                    result = predict_xray(xray)
                    if result is not None:
                        xray_grade, xray_conf, _ = result
                        xray_label = KL_LABELS[xray_grade]
                        if xray_grade == 0:
                            risk = "Low"
                        elif xray_grade == 1:
                            if risk == "Low":
                                risk = "Medium"
                        elif xray_grade == 2:
                            if risk == "Low":
                                risk = "Medium"
                        elif xray_grade >= 3:
                            risk = "High"
                        stage = xray_grade
                except Exception as e:
                    st.warning(f"X-ray analysis failed: {e}")

            assessment = {
                "date": datetime.now().strftime("%B %d, %Y"),
                "risk": risk,
                "stage": stage,
                "bmi": bmi,
                "weight": weight_kg,
                "height": height_cm,
                "xray_grade": xray_grade,
                "xray_confidence": xray_conf,
                "xray_label": xray_label,
                # --- symptom inputs (added for data persistence) ---
                "pain_level": pain_level,
                "morning_stiffness": stiffness,
                "swelling": swelling,
                "crepitus": crepitus,
                "injury_history": injury,
                "family_history": family,
                "physical_job": physical_job,
                "activity_level": activity,
            }

            users = load_users()
            users[st.session_state.username]["assessments"].append(assessment)
            save_users(users)
            st.session_state.user_data = users[st.session_state.username]

            # Reset form state
            st.session_state.form_pain_level = 2
            st.session_state.form_symptoms = {
                k: False for k in st.session_state.form_symptoms
            }

            # Trigger success screen on next run
            st.session_state.show_success = True
            st.rerun()

    # ====================== RIGHT: SIDE STATS ======================
    with col_right:
        total = len(assessments)

        st.markdown(
            f'<div style="background:white;border:1px solid #e5e7eb;'
            f'border-radius:14px;padding:18px;text-align:center;'
            f'box-shadow:0 2px 8px rgba(0,0,0,0.04);margin-bottom:12px;">'
            f'<div style="font-size:10px;color:#6b7280;text-transform:uppercase;'
            f'letter-spacing:1.5px;margin-bottom:4px;">Total Assessments</div>'
            f'<div style="font-size:42px;font-weight:800;color:#2563eb;'
            f'line-height:1;">{total}</div>'
            f'<div style="font-size:11px;color:#6b7280;margin-top:4px;">'
            f'checks completed</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if total > 0:
            last = assessments[-1]
            risk_bg = {"Low": "#d1fae5", "Medium": "#fef3c7",
                       "High": "#fee2e2"}.get(last["risk"], "#f3f4f6")
            risk_clr = {"Low": "#047857", "Medium": "#b45309",
                        "High": "#b91c1c"}.get(last["risk"], "#374151")
            st.markdown(
                f'<div style="background:white;border:1px solid #e5e7eb;'
                f'border-radius:14px;padding:16px;'
                f'box-shadow:0 2px 8px rgba(0,0,0,0.04);margin-bottom:12px;">'
                f'<div style="font-size:10px;color:#6b7280;text-transform:uppercase;'
                f'letter-spacing:1.5px;margin-bottom:6px;">Last Risk Level</div>'
                f'<div style="display:flex;align-items:center;gap:10px;">'
                f'<span style="background:{risk_bg};color:{risk_clr};'
                f'padding:4px 14px;border-radius:999px;font-size:13px;'
                f'font-weight:700;">{last["risk"]}</span>'
                f'<span style="font-size:12px;color:#6b7280;">'
                f'Stage {last["stage"]}</span>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div style="background:white;border:1px solid #e5e7eb;'
                f'border-radius:14px;padding:16px;'
                f'box-shadow:0 2px 8px rgba(0,0,0,0.04);margin-bottom:12px;">'
                f'<div style="font-size:10px;color:#6b7280;text-transform:uppercase;'
                f'letter-spacing:1.5px;margin-bottom:4px;">Last Assessment</div>'
                f'<div style="font-size:14px;font-weight:700;color:#0f172a;">'
                f'{last["date"]}</div>'
                f'<div style="font-size:11px;color:#6b7280;margin-top:2px;">'
                f'Most recent check</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="background:#f8fafc;border:1px dashed #cbd5e1;'
                'border-radius:14px;padding:18px;text-align:center;'
                'margin-bottom:12px;">'
                '<div style="font-size:12px;color:#6b7280;">'
                'No assessments yet</div>'
                '<div style="font-size:11px;color:#9ca3af;margin-top:2px;">'
                'Submit one to see your stats</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div style="background:linear-gradient(135deg,#dbeafe,#ede9fe);'
            'border-radius:14px;padding:14px;">'
            '<div style="font-size:10px;color:#1e40af;text-transform:uppercase;'
            'letter-spacing:1.5px;margin-bottom:6px;font-weight:700;">'
            '💡 Quick Tip</div>'
            '<div style="font-size:12px;color:#1e3a8a;line-height:1.5;">'
            'Re-assess monthly. Tracking changes over time gives you the '
            'most accurate picture of your knee health.</div>'
            '</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# DASHBOARD PAGE
# ============================================================
def render_dashboard():
    user = st.session_state.user_data
    full_name = user["full_name"]
    first_name = full_name.split()[0]
    initials = "".join([w[0] for w in full_name.split()[:2]]).upper()

    assessments = user.get("assessments", [])

    if not assessments:
        st.markdown(f"# Welcome back, {first_name}")
        st.info("You haven't run an assessment yet. Head to **Home** to start.")
        return

    latest = assessments[-1]
    risk = latest["risk"]
    stage = latest["stage"]
    bmi = latest["bmi"]

    if bmi < 18.5:
        bmi_cat = "Underweight"
    elif bmi < 25:
        bmi_cat = "Healthy"
    elif bmi < 30:
        bmi_cat = "Overweight"
    else:
        bmi_cat = "Obese"

    # Header row: greeting + retake button
    hcol1, hcol2 = st.columns([4, 1])
    with hcol1:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:16px;
                        margin-bottom:8px;">
                <div style="width:56px;height:56px;border-radius:50%;
                            background:linear-gradient(135deg,#60a5fa,#2563eb);
                            color:white;display:flex;align-items:center;
                            justify-content:center;font-size:22px;
                            font-weight:700;">
                    {initials}
                </div>
                <div>
                    <div style="font-size:24px;font-weight:800;color:#111827;">
                        Welcome back, {first_name}
                    </div>
                    <div style="font-size:13px;color:#6b7280;">
                        {full_name} &middot; Age {user['age']} &middot;
                        Last assessed: {latest['date']}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hcol2:
        st.markdown("<div style='padding-top:12px;'></div>",
                    unsafe_allow_html=True)
        if st.button("Retake Assessment", use_container_width=True,
                     type="primary", key="retake"):
            st.session_state.page = "home"
            st.rerun()

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # ===== Top row: 4 stat cards =====
    risk_colors = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}
    risk_bg = {"Low": "#d1fae5", "Medium": "#fef3c7", "High": "#fee2e2"}
    rcolor = risk_colors.get(risk, "#6b7280")

    bmi_color_top = "#10b981" if bmi_cat == "Healthy" else (
        "#f59e0b" if bmi_cat == "Overweight" else "#ef4444"
    )

    xray_grade = latest.get("xray_grade")
    xray_label = latest.get("xray_label", "Not uploaded")
    grade_colors = {0: "#10b981", 1: "#84cc16", 2: "#f59e0b",
                    3: "#f97316", 4: "#ef4444"}

    total_assessments = len(assessments)

    # ----- Calculate Risk Trend -----
    risk_score_map = {"Low": 0, "Medium": 1, "High": 2}
    recent = assessments[-5:]
    trend_scores = [risk_score_map.get(a["risk"], 0) for a in recent]

    if len(trend_scores) < 2:
        trend_label = "Baseline"
        trend_color = "#6b7280"
        trend_arrow = "&rarr;"
        trend_sub = "First check"
        sparkline_points = "4,18 76,18"
    else:
        diff = trend_scores[-1] - trend_scores[0]
        if diff > 0:
            trend_label = "Increasing"
            trend_color = "#ef4444"
            trend_arrow = "&nearr;"
        elif diff < 0:
            trend_label = "Improving"
            trend_color = "#10b981"
            trend_arrow = "&searr;"
        else:
            trend_label = "Stable"
            trend_color = "#6b7280"
            trend_arrow = "&rarr;"

        n = len(trend_scores)
        sparkline_pts = []
        for idx, score in enumerate(trend_scores):
            x = 4 + (idx / max(1, n - 1)) * 72
            y = 28 - (score / 2) * 24
            sparkline_pts.append(f"{x:.1f},{y:.1f}")
        sparkline_points = " ".join(sparkline_pts)
        trend_sub = f"Across {n} checks"

    last_pt = sparkline_points.split()[-1]
    last_x, last_y = last_pt.split(",")

    st.markdown(
        f"""
        <div style="display:grid;grid-template-columns:repeat(4,1fr);
                    gap:16px;margin-bottom:16px;">
            <div style="background:white;padding:20px;border-radius:14px;
                        border:1px solid #e5e7eb;
                        box-shadow:0 2px 8px rgba(0,0,0,0.04);">
                <div style="font-size:11px;color:#6b7280;
                            text-transform:uppercase;letter-spacing:1px;
                            margin-bottom:6px;">
                    BMI
                </div>
                <div style="font-size:28px;font-weight:800;color:{bmi_color_top};">
                    {bmi}
                </div>
                <div style="font-size:12px;color:#6b7280;margin-top:4px;">
                    {bmi_cat}
                </div>
            </div>
            <div style="background:white;padding:20px;border-radius:14px;
                        border:1px solid #e5e7eb;
                        box-shadow:0 2px 8px rgba(0,0,0,0.04);">
                <div style="font-size:11px;color:#6b7280;
                            text-transform:uppercase;letter-spacing:1px;
                            margin-bottom:6px;">
                    Body
                </div>
                <div style="font-size:28px;font-weight:800;color:#111827;">
                    {latest['weight']} kg
                </div>
                <div style="font-size:12px;color:#6b7280;margin-top:4px;">
                    Height: {latest['height']} cm
                </div>
            </div>
            <div style="background:white;padding:20px;border-radius:14px;
                        border:1px solid #e5e7eb;
                        box-shadow:0 2px 8px rgba(0,0,0,0.04);">
                <div style="font-size:11px;color:#6b7280;
                            text-transform:uppercase;letter-spacing:1px;
                            margin-bottom:6px;">
                    Assessments
                </div>
                <div style="font-size:28px;font-weight:800;color:#2563eb;">
                    {total_assessments}
                </div>
                <div style="font-size:12px;color:#6b7280;margin-top:4px;">
                    Total checks done
                </div>
            </div>
            <div style="background:white;padding:20px;border-radius:14px;
                        border:1px solid #e5e7eb;
                        box-shadow:0 2px 8px rgba(0,0,0,0.04);">
                <div style="font-size:11px;color:#6b7280;
                            text-transform:uppercase;letter-spacing:1px;
                            margin-bottom:6px;">
                    Risk Trend
                </div>
                <div style="display:flex;align-items:center;gap:12px;
                            margin-top:8px;">
                    <svg width="80" height="36" viewBox="0 0 80 36"
                         xmlns="http://www.w3.org/2000/svg">
                        <polyline points="{sparkline_points}" fill="none"
                                  stroke="{trend_color}" stroke-width="2.5"
                                  stroke-linecap="round"
                                  stroke-linejoin="round"/>
                        <circle cx="{last_x}" cy="{last_y}" r="3.5"
                                fill="{trend_color}"/>
                    </svg>
                    <div>
                        <div style="font-size:16px;font-weight:700;
                                    color:{trend_color};">
                            {trend_arrow} {trend_label}
                        </div>
                        <div style="font-size:11px;color:#6b7280;">
                            {trend_sub}
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ===== Middle row: Visual indicators =====
    mcol1, mcol2, mcol3 = st.columns([1, 1, 1])

    # ----- Left: Risk Level milestone -----
    with mcol1:
        risk_stages = ["Low", "Medium", "High"]
        risk_stage_colors_list = ["#10b981", "#f59e0b", "#ef4444"]
        current_risk_idx = risk_stages.index(risk) if risk in risk_stages else 0
        progress_pct = (current_risk_idx / max(1, len(risk_stages) - 1)) * 100
        active_color = risk_stage_colors_list[current_risk_idx]
        active_glow = {"#10b981": "#a7f3d0", "#f59e0b": "#fed7aa", "#ef4444": "#fecaca"}.get(active_color, "#e5e7eb")

        circles_parts = []
        for i, stage_name in enumerate(risk_stages):
            is_active = i == current_risk_idx
            stage_color = risk_stage_colors_list[i] if i <= current_risk_idx else "#e5e7eb"
            text_color = "white" if i <= current_risk_idx else "#9ca3af"
            size = 44 if is_active else 32
            font_size = 16 if is_active else 13
            label_color = active_color if is_active else "#6b7280"
            label_weight = "600" if is_active else "400"
            ring = f"box-shadow:0 0 0 4px {active_glow};" if is_active else ""
            border_white = "border:2px solid white;" if i > 0 else ""
            circle = f'<div style="position:relative;z-index:2;text-align:center;flex:1;display:flex;flex-direction:column;align-items:center;"><div style="width:{size}px;height:{size}px;border-radius:50%;background:{stage_color};color:{text_color};display:flex;align-items:center;justify-content:center;font-weight:600;font-size:{font_size}px;{ring}{border_white}box-sizing:content-box;">{i+1}</div><div style="font-size:11px;color:{label_color};margin-top:8px;font-weight:{label_weight};">{stage_name}</div></div>'
            circles_parts.append(circle)
        circles_html = "".join(circles_parts)

        html = (
            f'<div style="background:white;border-radius:14px;padding:24px;border:1px solid #e5e7eb;height:260px;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
            f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;font-weight:600;margin-bottom:32px;">Risk Level Progression</div>'
            f'<div style="position:relative;padding:0 20px;">'
            f'<div style="position:absolute;top:22px;left:60px;right:60px;height:2px;background:#e5e7eb;z-index:1;"></div>'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;position:relative;z-index:2;">{circles_html}</div>'
            f'</div>'
            f'<div style="text-align:center;margin-top:32px;font-size:13px;color:#475569;">Current level: <span style="color:{active_color};font-weight:600;">{risk}</span></div>'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    # ----- Middle: KL Severity milestone -----
    with mcol2:
        kl_stages = ["Normal", "Doubtful", "Mild", "Moderate", "Severe"]
        kl_stage_colors = ["#10b981", "#84cc16", "#f59e0b", "#f97316", "#ef4444"]
        if xray_grade is not None:
            current_kl_idx = xray_grade
        else:
            current_kl_idx = stage if isinstance(stage, int) else 0
        current_kl_idx = max(0, min(4, current_kl_idx))
        active_kl_color = kl_stage_colors[current_kl_idx]
        active_kl_glow = {"#10b981": "#a7f3d0", "#84cc16": "#d9f99d", "#f59e0b": "#fed7aa", "#f97316": "#fed7aa", "#ef4444": "#fecaca"}.get(active_kl_color, "#e5e7eb")

        kl_circles_parts = []
        for i, stage_name in enumerate(kl_stages):
            is_active = i == current_kl_idx
            stage_color = kl_stage_colors[i] if i <= current_kl_idx else "#e5e7eb"
            text_color = "white" if i <= current_kl_idx else "#9ca3af"
            size = 38 if is_active else 28
            font_size = 14 if is_active else 12
            label_color = active_kl_color if is_active else "#6b7280"
            label_weight = "600" if is_active else "400"
            ring = f"box-shadow:0 0 0 3px {active_kl_glow};" if is_active else ""
            border_white = "border:2px solid white;" if i > 0 else ""
            circle = f'<div style="position:relative;z-index:3;text-align:center;flex:1;display:flex;flex-direction:column;align-items:center;"><div style="width:{size}px;height:{size}px;border-radius:50%;background:{stage_color};color:{text_color};display:flex;align-items:center;justify-content:center;font-weight:600;font-size:{font_size}px;{ring}{border_white}box-sizing:content-box;">{i}</div><div style="font-size:10px;color:{label_color};margin-top:8px;font-weight:{label_weight};line-height:1.2;white-space:nowrap;">{stage_name}</div></div>'
            kl_circles_parts.append(circle)
        kl_circles_html = "".join(kl_circles_parts)

        source_text = "From X-ray analysis" if xray_grade is not None else "Estimated from symptoms"

        html = (
            f'<div style="background:white;border-radius:14px;padding:24px;border:1px solid #e5e7eb;height:260px;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
            f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;font-weight:600;margin-bottom:32px;">KL Severity Progression</div>'
            f'<div style="position:relative;padding:0 20px;">'
            f'<div style="position:absolute;top:18px;left:42px;right:42px;height:2px;background:#e5e7eb;z-index:1;"></div>'
            f'<div style="display:flex;justify-content:space-between;align-items:flex-start;position:relative;z-index:2;">{kl_circles_html}</div>'
            f'</div>'
            f'<div style="text-align:center;margin-top:32px;font-size:13px;color:#475569;">Stage {current_kl_idx}: <span style="color:{active_kl_color};font-weight:600;">{kl_stages[current_kl_idx]}</span><div style="font-size:11px;color:#9ca3af;margin-top:2px;">{source_text}</div></div>'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    # ----- Right: BMI gauge -----
    with mcol3:
        bmi_min, bmi_max = 15, 40
        bmi_clamped = max(bmi_min, min(bmi_max, bmi))
        bmi_pct = ((bmi_clamped - bmi_min) / (bmi_max - bmi_min)) * 100
        bmi_color_gauge = {"Underweight": "#3b82f6", "Healthy": "#10b981", "Overweight": "#f59e0b", "Obese": "#ef4444"}.get(bmi_cat, "#6b7280")

        html = (
            f'<div style="background:white;border-radius:14px;padding:24px;border:1px solid #e5e7eb;height:260px;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
            f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;font-weight:600;margin-bottom:24px;">BMI Indicator</div>'
            f'<div style="text-align:center;margin:30px 0 28px 0;">'
            f'<div style="font-size:36px;font-weight:800;color:{bmi_color_gauge};line-height:1;">{bmi}</div>'
            f'<div style="font-size:13px;color:#475569;margin-top:4px;font-weight:500;">{bmi_cat}</div>'
            f'</div>'
            f'<div style="position:relative;height:14px;background:linear-gradient(90deg,#3b82f6 0%,#3b82f6 14%,#10b981 14%,#10b981 40%,#f59e0b 40%,#f59e0b 60%,#ef4444 60%,#ef4444 100%);border-radius:7px;margin:0 6px;">'
            f'<div style="position:absolute;top:-4px;left:{bmi_pct}%;margin-left:-3px;width:6px;height:22px;background:#0f172a;border-radius:3px;box-shadow:0 2px 6px rgba(0,0,0,0.25);"></div>'
            f'</div>'
            f'<div style="display:flex;justify-content:space-between;margin-top:10px;padding:0 6px;font-size:9px;color:#6b7280;"><div>15</div><div>18.5</div><div>25</div><div>30</div><div>40+</div></div>'
            f'<div style="display:flex;justify-content:space-between;margin-top:2px;padding:0 6px;font-size:9px;color:#9ca3af;"><div>Under</div><div>Healthy</div><div>Over</div><div>Obese</div></div>'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # ===== Second row: Recommendations + X-ray detail =====
    rcol1, rcol2 = st.columns([1.3, 1])

    # Recommendations
    with rcol1:
        if risk == "Low":
            tips = [
                "Maintain regular low-impact exercise",
                "Keep a healthy weight",
                "Stretch leg muscles daily",
                "Wear supportive footwear",
            ]
        elif risk == "Medium":
            tips = [
                "Maintain a healthy weight",
                "Engage in low-impact exercises",
                "Strengthen muscles around the knees",
                "Consider consulting a specialist",
            ]
        else:
            tips = [
                "Consult an orthopaedic specialist soon",
                "Avoid high-impact activities",
                "Use heat or cold therapy for pain",
                "Maintain gentle movement",
            ]

        tips_html = "".join([
            f'<div style="display:flex;align-items:flex-start;gap:10px;padding:8px 0;"><div style="width:6px;height:6px;border-radius:50%;background:#2563eb;margin-top:7px;flex-shrink:0;"></div><div style="font-size:13px;color:#374151;line-height:1.5;">{t}</div></div>'
            for t in tips
        ])

        html = (
            f'<div style="background:white;border-radius:14px;padding:20px;border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
            f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;font-weight:600;">Preventive Recommendations</div>'
            f'{tips_html}'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    # X-ray detail
    with rcol2:
        if xray_grade is None:
            xray_inner = '<div style="text-align:center;color:#9ca3af;padding:30px 10px;"><div style="font-size:13px;">No X-ray uploaded</div><div style="font-size:11px;margin-top:4px;">Upload one for imaging analysis</div></div>'
        else:
            xray_conf = latest.get("xray_confidence", 0) or 0
            xcolor_inner = grade_colors.get(xray_grade, "#6b7280")
            desc = KL_DESCRIPTIONS.get(xray_grade, "")
            if len(desc) > 80:
                desc = desc[:80] + "..."

            xray_inner = (
                f'<div style="text-align:center;padding:6px 4px;">'
                f'<div style="font-size:11px;color:#6b7280;letter-spacing:1px;text-transform:uppercase;margin-bottom:6px;">KL Grade {xray_grade}</div>'
                f'<div style="font-size:24px;font-weight:800;color:{xcolor_inner};margin-bottom:2px;">{xray_label}</div>'
                f'<div style="font-size:12px;color:#6b7280;margin-bottom:10px;">Confidence: {xray_conf:.0%}</div>'
                f'<div style="font-size:11px;color:#9ca3af;line-height:1.5;padding:0 8px;">{desc}</div>'
                f'</div>'
            )

        html = (
            f'<div style="background:white;border-radius:14px;padding:20px;border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
            f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:1px;font-weight:600;margin-bottom:8px;">X-Ray Analysis Detail</div>'
            f'{xray_inner}'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # ===== Bottom row: Assessment History =====
    history_rows = ""
    for a in reversed(assessments[-5:]):
        bclr = risk_colors.get(a['risk'], "#6b7280")
        bbg = risk_bg.get(a['risk'], "#f3f4f6")
        history_rows += f"""
        <div style="display:grid;
                    grid-template-columns:2fr 1fr 1fr 2fr;
                    padding:10px 12px;border-bottom:1px solid #f3f4f6;
                    align-items:center;font-size:13px;">
            <div style="color:#374151;">{a['date']}</div>
            <div>
                <span style="background:{bbg};color:{bclr};
                             padding:2px 10px;border-radius:999px;
                             font-size:11px;font-weight:600;">
                    {a['risk']}
                </span>
            </div>
            <div style="color:#374151;">Stage {a['stage']}</div>
            <div style="color:#6b7280;font-size:12px;">
                BMI {a.get('bmi','—')} &middot; {a.get('weight','—')} kg
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div style="background:white;border-radius:14px;padding:16px 0;
                    border:1px solid #e5e7eb;
                    box-shadow:0 2px 8px rgba(0,0,0,0.04);">
            <div style="padding:0 16px 12px 16px;font-size:11px;
                        color:#6b7280;text-transform:uppercase;
                        letter-spacing:1px;font-weight:600;
                        border-bottom:2px solid #e5e7eb;">
                Assessment History
            </div>
            <div style="display:grid;
                        grid-template-columns:2fr 1fr 1fr 2fr;
                        padding:8px 12px;color:#9ca3af;
                        font-size:11px;text-transform:uppercase;
                        letter-spacing:0.5px;font-weight:600;">
                <div>Date</div>
                <div>Risk</div>
                <div>Severity</div>
                <div>Body</div>
            </div>
            {history_rows}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# CHATBOT PAGE
# ============================================================
def get_bot_reply(msg, history=None):
    """
    Get a reply from the AI chatbot.
    First tries the LLM API. If that fails, falls back to rule-based
    responses for common questions so the demo never breaks.
    """

    # ----- Try LLM API first -----
    try:
        client = OpenAI(
            api_key=st.secrets["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1"
        )

        messages = [{
            "role": "system",
            "content": (
                "You are OsteoBot, an AI healthcare assistant focused on "
                "knee osteoarthritis (KOA). Answer clearly, professionally, "
                "and concisely (3-5 sentences typical). "
                "Topics you cover: KOA symptoms, risk factors, prevention, "
                "exercises, lifestyle advice, when to see a doctor, "
                "Kellgren-Lawrence grading. "
                "Do not provide medical diagnosis. If asked something "
                "outside of knee/joint health, politely redirect the user "
                "back to knee health topics."
            )
        }]

        if history:
            for role, text in history[-6:]:
                api_role = "assistant" if role == "assistant" else "user"
                messages.append({"role": api_role, "content": text})

        messages.append({"role": "user", "content": msg})

        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b:free",
            messages=messages,
        )

        return completion.choices[0].message.content

    except Exception:
        # ----- Fallback: rule-based responses (offline-safe) -----
        return fallback_reply(msg)


def fallback_reply(msg):
    """Rule-based fallback when the LLM API is unavailable."""
    import re
    text = msg.lower().strip()

    # Emergency
    if re.search(r"severe pain|can'?t walk|emergency|fever.*knee", text):
        return (
            "The symptoms you describe could be serious. Please contact "
            "a doctor or visit a healthcare facility today. If pain is "
            "severe or you cannot walk, seek emergency care immediately. "
            "OsteoBot is not a substitute for professional medical advice."
        )

    # Greetings
    if re.search(r"\b(hi|hello|hey|salaam|salam|marhaba)\b|"
                 r"good (morning|afternoon|evening)", text):
        return ("Hi! I'm OsteoBot. Ask me about knee osteoarthritis - "
                "symptoms, risk factors, prevention, exercises, or "
                "anything related.")

    if re.search(r"\b(bye|goodbye|see you|exit)\b", text):
        return "Take care of your knees! Goodbye."

    if re.search(r"\b(thank|thanks|shukran)\b", text):
        return "You're welcome! Is there anything else I can help with?"

    # What is KOA
    if re.search(r"what is.*(osteoarthritis|koa|arthritis)|"
                 r"explain.*(osteoarthritis|koa)|"
                 r"tell me about.*(osteoarthritis|koa)", text):
        return (
            "Knee osteoarthritis (KOA) is a joint disorder where the "
            "cartilage cushioning the bones in the knee gradually wears "
            "down. This causes pain, stiffness, swelling, and reduced "
            "mobility. It is most common in adults over 45, especially "
            "those who are overweight, have had knee injuries, or do "
            "physically demanding work."
        )

    # Risk factors
    if re.search(r"risk factor|what causes|why.*arthritis|"
                 r"am i at risk|who gets", text):
        return (
            "Major KOA risk factors include:\n\n"
            "- Age over 45\n"
            "- Female sex (especially after menopause)\n"
            "- High BMI / obesity\n"
            "- Previous knee injury or surgery\n"
            "- Family history of arthritis\n"
            "- Physically demanding occupation\n"
            "- Joint overuse from sports"
        )

    # Symptoms
    if re.search(r"symptom|signs|how do i know", text):
        return (
            "Common KOA symptoms include:\n\n"
            "- Pain that worsens with activity\n"
            "- Stiffness, especially in the morning\n"
            "- Swelling around the joint\n"
            "- Clicking or grinding sounds (crepitus)\n"
            "- Reduced range of motion\n"
            "- Knee feeling unstable\n\n"
            "Try the Home assessment form for a personalised risk score."
        )

    # Prevention
    if re.search(r"prevent|avoid|how to stop|how to keep.*healthy", text):
        return (
            "Prevention focuses on:\n\n"
            "- Maintaining a healthy weight\n"
            "- Regular low-impact exercise\n"
            "- Avoiding repetitive knee stress\n"
            "- Anti-inflammatory diet (omega-3s, fruits, vegetables)\n"
            "- Treating knee injuries promptly\n"
            "- Strengthening leg muscles"
        )

    # Exercises
    if re.search(r"exercise|workout|stretch|physio|fitness", text):
        return (
            "Recommended low-impact exercises:\n\n"
            "- Walking - 20 to 30 min daily\n"
            "- Stationary cycling - 15 to 20 min\n"
            "- Swimming or water aerobics\n"
            "- Quadriceps strengthening (straight-leg raises)\n"
            "- Hamstring curls and calf raises\n"
            "- Gentle yoga or tai chi\n\n"
            "Avoid deep squats, running on hard surfaces, and jumping "
            "if you have existing knee pain."
        )

    # Diet
    if re.search(r"diet|food|nutrition|eat|meal", text):
        return (
            "An anti-inflammatory diet supports joint health:\n\n"
            "- Omega-3 rich foods (salmon, walnuts, flaxseed)\n"
            "- Plenty of fruits and vegetables\n"
            "- Whole grains over refined carbs\n"
            "- Olive oil for cooking\n"
            "- Adequate vitamin D and calcium\n"
            "- Limit processed foods and sugary drinks"
        )

    # KL scale
    if re.search(r"kl scale|kellgren|grading|severity grade", text):
        return (
            "The Kellgren-Lawrence (KL) scale grades KOA severity from "
            "0 to 4 based on X-ray findings:\n\n"
            "- Grade 0: Normal (no signs)\n"
            "- Grade 1: Doubtful (very minor changes)\n"
            "- Grade 2: Mild (small osteophytes)\n"
            "- Grade 3: Moderate (joint narrowing)\n"
            "- Grade 4: Severe (large osteophytes, deformity)"
        )

    # When to see a doctor
    if re.search(r"see.*doctor|specialist|when.*doctor|consult", text):
        return (
            "See a doctor if:\n\n"
            "- Knee pain lasts more than 2 weeks\n"
            "- Pain interferes with sleep or daily life\n"
            "- You see significant swelling or redness\n"
            "- The knee gives way or feels unstable\n"
            "- You have fever along with joint pain"
        )

    # About bot
    if re.search(r"who are you|what.*you do|what is osteobot|"
                 r"how.*you work", text):
        return (
            "I'm OsteoBot, an AI-assisted tool for knee osteoarthritis "
            "awareness. I can:\n\n"
            "- Run a risk assessment from your symptoms\n"
            "- Grade knee X-rays on the KL scale\n"
            "- Answer questions about KOA, prevention, and exercises\n\n"
            "I'm an academic project, not a substitute for a doctor."
        )

    # Help
    if re.search(r"^help$|menu|options|what can i ask", text):
        return (
            "You can ask me about:\n\n"
            "- What is knee osteoarthritis?\n"
            "- What are the risk factors?\n"
            "- What are the symptoms?\n"
            "- How can I prevent it?\n"
            "- What exercises should I do?\n"
            "- What should I eat?\n"
            "- Explain the KL scale\n"
            "- Should I see a doctor?"
        )

    # Generic fallback
    return (
        "I'm currently running in limited mode and may not have an "
        "answer for that specific question. Try asking about knee "
        "osteoarthritis basics, symptoms, prevention, exercises, "
        "diet, or the KL grading scale. Type 'help' to see the full "
        "list of topics."
    )


def render_chatbot():
    st.markdown("# Chat with OsteoBot")
    st.caption("Ask anything about knee osteoarthritis.")

    if "chat_history" not in st.session_state:
        first = st.session_state.user_data["full_name"].split()[0]
        st.session_state.chat_history = [
            ("assistant", f"Hello {first}, I'm OsteoBot. Ask me about knee "
             "osteoarthritis, symptoms, prevention, or exercises.")
        ]

    with st.container(border=True):
        st.write("**Try a question:**")

        cols = st.columns(3)
        prompts = [
            "What is knee osteoarthritis?",
            "What are the symptoms of knee osteoarthritis?",
            "How can I prevent knee osteoarthritis?",
        ]

        for i, p in enumerate(prompts):
            if cols[i].button(p, key=f"qp_{i}", use_container_width=True):
                st.session_state.chat_history.append(("user", p))
                with st.spinner("OsteoBot is thinking..."):
                    reply = get_bot_reply(p, st.session_state.chat_history)
                st.session_state.chat_history.append(("assistant", reply))
                save_chat_message(p, reply)
                st.rerun()

        st.divider()

        for role, text in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(text)

        msg = st.chat_input("Type your question...")

        if msg:
            st.session_state.chat_history.append(("user", msg))
            with st.spinner("OsteoBot is thinking..."):
                reply = get_bot_reply(msg, st.session_state.chat_history)
            st.session_state.chat_history.append(("assistant", reply))
            save_chat_message(msg, reply)
            st.rerun()
    
    # ----- Chat data controls -----
    saved = st.session_state.user_data.get("chat_history", [])
    if saved:
        transcript = "\n\n".join(
            f"[{m.get('created_at','')}]\nYou: {m.get('message_text','')}\n"
            f"OsteoBot: {m.get('response_text','')}"
            for m in saved
        )
        dcol, ccol = st.columns(2)
        if dcol.download_button(
            "Download My Chat History",
            data=transcript,
            file_name=f"osteobot_chat_{st.session_state.username}.txt",
            mime="text/plain",
            use_container_width=True,
        ):
            append_export_log(st.session_state.username, "Chat History")
        if ccol.button("Clear Chat History", use_container_width=True):
            users = load_users()
            users[st.session_state.username]["chat_history"] = []
            save_users(users)
            st.session_state.user_data = users[st.session_state.username]
            st.session_state.pop("chat_history", None)
            st.rerun()

# ============================================================
# ADMIN PANEL
# ============================================================
def render_admin():
    st.markdown(
        '<div style="font-size:26px;font-weight:800;color:#0f172a;'
        'margin-bottom:2px;">Admin Panel</div>'
        '<div style="font-size:13px;color:#6b7280;margin-bottom:16px;">'
        'System administration and user management.</div>',
        unsafe_allow_html=True,
    )

    users = load_users()
    # Exclude admin accounts from user stats
    real_users = {u: d for u, d in users.items() if not d.get("is_admin")}

    # ---- Compute system stats ----
    total_users = len(real_users)
    total_assessments = sum(len(d.get("assessments", [])) for d in real_users.values())

    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    for d in real_users.values():
        for a in d.get("assessments", []):
            r = a.get("risk")
            if r in risk_counts:
                risk_counts[r] += 1

    # ===== System Overview =====
    st.markdown(
        '<div style="font-size:11px;color:#2563eb;font-weight:700;'
        'text-transform:uppercase;letter-spacing:1.2px;margin:8px 0 10px 0;'
        'border-left:3px solid #2563eb;padding-left:8px;">System Overview</div>',
        unsafe_allow_html=True,
    )

    total_risk = max(1, sum(risk_counts.values()))
    low_pct = risk_counts["Low"] / total_risk * 100
    med_pct = risk_counts["Medium"] / total_risk * 100
    high_pct = risk_counts["High"] / total_risk * 100

    st.markdown(
        f'<div style="display:grid;grid-template-columns:repeat(3,1fr);'
        f'gap:16px;margin-bottom:16px;">'
        f'<div style="background:white;padding:20px;border-radius:14px;'
        f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
        f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;'
        f'letter-spacing:1px;margin-bottom:6px;">Total Users</div>'
        f'<div style="font-size:32px;font-weight:800;color:#2563eb;">{total_users}</div>'
        f'<div style="font-size:12px;color:#6b7280;margin-top:4px;">'
        f'registered accounts</div></div>'
        f'<div style="background:white;padding:20px;border-radius:14px;'
        f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
        f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;'
        f'letter-spacing:1px;margin-bottom:6px;">Total Assessments</div>'
        f'<div style="font-size:32px;font-weight:800;color:#10b981;">{total_assessments}</div>'
        f'<div style="font-size:12px;color:#6b7280;margin-top:4px;">'
        f'completed checks</div></div>'
        f'<div style="background:white;padding:20px;border-radius:14px;'
        f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
        f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;'
        f'letter-spacing:1px;margin-bottom:6px;">Avg per User</div>'
        f'<div style="font-size:32px;font-weight:800;color:#f59e0b;">'
        f'{(total_assessments / max(1, total_users)):.1f}</div>'
        f'<div style="font-size:12px;color:#6b7280;margin-top:4px;">'
        f'assessments / user</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ===== Risk Distribution Chart =====
    st.markdown(
        f'<div style="background:white;padding:20px;border-radius:14px;'
        f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);'
        f'margin-bottom:16px;">'
        f'<div style="font-size:11px;color:#6b7280;text-transform:uppercase;'
        f'letter-spacing:1px;margin-bottom:14px;font-weight:600;">'
        f'Risk Level Distribution (All Users)</div>'
        f'<div style="display:flex;align-items:flex-end;gap:24px;height:160px;'
        f'padding:0 20px;">'
        f'<div style="flex:1;text-align:center;display:flex;'
        f'flex-direction:column;justify-content:flex-end;height:100%;">'
        f'<div style="font-size:18px;font-weight:700;color:#10b981;'
        f'margin-bottom:6px;">{risk_counts["Low"]}</div>'
        f'<div style="background:#10b981;border-radius:8px 8px 0 0;'
        f'height:{max(4, low_pct)}%;min-height:4px;"></div>'
        f'<div style="font-size:12px;color:#374151;margin-top:8px;'
        f'font-weight:500;">Low</div></div>'
        f'<div style="flex:1;text-align:center;display:flex;'
        f'flex-direction:column;justify-content:flex-end;height:100%;">'
        f'<div style="font-size:18px;font-weight:700;color:#f59e0b;'
        f'margin-bottom:6px;">{risk_counts["Medium"]}</div>'
        f'<div style="background:#f59e0b;border-radius:8px 8px 0 0;'
        f'height:{max(4, med_pct)}%;min-height:4px;"></div>'
        f'<div style="font-size:12px;color:#374151;margin-top:8px;'
        f'font-weight:500;">Medium</div></div>'
        f'<div style="flex:1;text-align:center;display:flex;'
        f'flex-direction:column;justify-content:flex-end;height:100%;">'
        f'<div style="font-size:18px;font-weight:700;color:#ef4444;'
        f'margin-bottom:6px;">{risk_counts["High"]}</div>'
        f'<div style="background:#ef4444;border-radius:8px 8px 0 0;'
        f'height:{max(4, high_pct)}%;min-height:4px;"></div>'
        f'<div style="font-size:12px;color:#374151;margin-top:8px;'
        f'font-weight:500;">High</div></div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ===== User Management =====
    st.markdown(
        '<div style="font-size:11px;color:#2563eb;font-weight:700;'
        'text-transform:uppercase;letter-spacing:1.2px;margin:16px 0 10px 0;'
        'border-left:3px solid #2563eb;padding-left:8px;">User Management</div>',
        unsafe_allow_html=True,
    )

    if not real_users:
        st.info("No registered users yet.")
    else:
        # Table header
        st.markdown(
            '<div style="display:grid;'
            'grid-template-columns:2fr 2fr 1fr 1fr 1fr;'
            'padding:10px 14px;background:white;border:1px solid #e5e7eb;'
            'border-radius:10px 10px 0 0;font-size:11px;color:#6b7280;'
            'text-transform:uppercase;letter-spacing:0.5px;font-weight:600;">'
            '<div>Username</div><div>Full Name</div><div>Age</div>'
            '<div>Assessments</div><div>Action</div></div>',
            unsafe_allow_html=True,
        )

        for uname, d in real_users.items():
            ucol1, ucol2, ucol3, ucol4, ucol5 = st.columns([2, 2, 1, 1, 1])
            with ucol1:
                st.markdown(f"**{uname}**")
            with ucol2:
                st.write(d.get("full_name", "—"))
            with ucol3:
                st.write(str(d.get("age", "—")))
            with ucol4:
                st.write(str(len(d.get("assessments", []))))
            with ucol5:
                if st.button("Delete", key=f"del_{uname}",
                             use_container_width=True):
                    users_now = load_users()
                    if uname in users_now:
                        del users_now[uname]
                        save_users(users_now)
                    st.rerun()

# ===== Manage Educational Content =====
    st.markdown(
        '<div style="font-size:11px;color:#2563eb;font-weight:700;'
        'text-transform:uppercase;letter-spacing:1.2px;margin:20px 0 10px 0;'
        'border-left:3px solid #2563eb;padding-left:8px;">'
        'Manage Educational Content</div>',
        unsafe_allow_html=True,
    )

    edu_items = load_education()

    # Add new resource form
    with st.expander("➕ Add New Resource"):
        with st.form("add_edu", clear_on_submit=True):
            new_title = st.text_input("Title")
            new_desc = st.text_area("Description", height=80)
            new_url = st.text_input("URL (YouTube or article link)")
            new_type = st.selectbox("Type", ["Video", "Article"])
            add_submitted = st.form_submit_button(
                "Add Resource", type="primary", use_container_width=True
            )
            if add_submitted:
                if new_title and new_url:
                    edu_items.append({
                        "title": new_title,
                        "description": new_desc,
                        "url": new_url,
                        "type": new_type,
                    })
                    save_education(edu_items)
                    st.success("Resource added.")
                    st.rerun()
                else:
                    st.error("Title and URL are required.")

    # Existing resources list
    if not edu_items:
        st.info("No educational resources yet. Add one above.")
    else:
        for i, item in enumerate(edu_items):
            ecol1, ecol2 = st.columns([5, 1])
            with ecol1:
                st.markdown(
                    f'<div style="background:white;padding:12px 16px;'
                    f'border:1px solid #e5e7eb;border-radius:10px;'
                    f'margin-bottom:6px;">'
                    f'<div style="font-size:13px;font-weight:600;color:#0f172a;">'
                    f'{item["title"]} '
                    f'<span style="font-size:10px;background:#dbeafe;'
                    f'color:#1e40af;padding:2px 8px;border-radius:999px;'
                    f'margin-left:6px;">{item.get("type","Link")}</span></div>'
                    f'<div style="font-size:11px;color:#6b7280;margin-top:2px;">'
                    f'{item.get("description","")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with ecol2:
                if st.button("Delete", key=f"del_edu_{i}",
                             use_container_width=True):
                    edu_items.pop(i)
                    save_education(edu_items)
                    st.rerun()

# ===== Database Backup =====
    st.markdown(
        '<div style="font-size:11px;color:#2563eb;font-weight:700;'
        'text-transform:uppercase;letter-spacing:1.2px;margin:20px 0 10px 0;'
        'border-left:3px solid #2563eb;padding-left:8px;">Database Backup</div>',
        unsafe_allow_html=True,
    )

    bcol1, bcol2 = st.columns([1, 1])

    with bcol1:
        # Prepare backup data (the full users.json)
        backup_json = json.dumps(users, indent=2)
        backup_filename = f"osteobot_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        st.markdown(
            '<div style="background:white;padding:18px;border-radius:14px;'
            'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);'
            'margin-bottom:8px;">'
            '<div style="font-size:13px;font-weight:700;color:#0f172a;'
            'margin-bottom:6px;">Download Backup</div>'
            '<div style="font-size:12px;color:#475569;line-height:1.6;'
            'margin-bottom:12px;">Export all user accounts and assessment '
            'data as a timestamped JSON file.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        if st.download_button(
            label="Download Backup (.json)",
            data=backup_json,
            file_name=backup_filename,
            mime="application/json",
            use_container_width=True,
            type="primary",
            key="download_backup",
        ):
            append_backup_log(
                st.session_state.username, backup_filename, "Backup"
            )
        

    with bcol2:
        st.markdown(
            '<div style="background:white;padding:18px;border-radius:14px;'
            'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);'
            'margin-bottom:8px;">'
            '<div style="font-size:13px;font-weight:700;color:#0f172a;'
            'margin-bottom:6px;">Restore Backup</div>'
            '<div style="font-size:12px;color:#475569;line-height:1.6;'
            'margin-bottom:12px;">Upload a previous backup file to restore '
            'the database. This overwrites current data.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        restore_file = st.file_uploader(
            "Upload backup",
            type=["json"],
            key="restore_backup",
            label_visibility="collapsed",
        )

        if restore_file is not None:
            if st.button("Restore from this file", use_container_width=True,
                         key="confirm_restore"):
                ok = False
                try:
                    restored = json.load(restore_file)
                    save_users(restored)
                    ok = True
                except Exception as e:
                    append_backup_log(
                        st.session_state.username, restore_file.name,
                        "Restore", "Failed",
                    )
                    st.error(f"Restore failed: {e}")
                if ok:
                    append_backup_log(
                        st.session_state.username, restore_file.name,
                        "Restore", "Success",
                    )
                    st.success("Database restored successfully.")
                    st.rerun()

    # ===== Backup audit log =====
    # ===== Backup audit log =====
    if os.path.exists(BACKUP_LOG_FILE):
        with open(BACKUP_LOG_FILE) as f:
            _log = json.load(f)
        if _log:
            st.markdown(
                '<div style="font-size:11px;color:#2563eb;font-weight:700;'
                'text-transform:uppercase;letter-spacing:1.2px;'
                'margin:20px 0 10px 0;border-left:3px solid #2563eb;'
                'padding-left:8px;">Backup Audit Log</div>',
                unsafe_allow_html=True,
            )
            status_colors = {"Success": "#16a34a", "Failed": "#dc2626"}
            rows_html = ""
            for entry in _log[::-1][:10]:
                s = entry.get("restore_status", "\u2014")
                s_color = status_colors.get(s, "#9ca3af")
                rows_html += (
                    '<tr>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#0f172a;'
                    f'border-top:1px solid #f1f5f9;">{entry.get("admin_user_id","\u2014")}</td>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#475569;'
                    f'border-top:1px solid #f1f5f9;font-family:monospace;">'
                    f'{entry.get("backup_file","\u2014")}</td>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#0f172a;'
                    f'border-top:1px solid #f1f5f9;">{entry.get("backup_type","\u2014")}</td>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#475569;'
                    f'border-top:1px solid #f1f5f9;">{entry.get("created_at","\u2014")}</td>'
                    f'<td style="padding:9px 14px;font-size:12px;font-weight:600;'
                    f'color:{s_color};border-top:1px solid #f1f5f9;">{s}</td>'
                    '</tr>'
                )
            header_style = (
                'padding:10px 14px;font-size:10px;color:#6b7280;'
                'text-transform:uppercase;letter-spacing:0.8px;'
                'text-align:left;font-weight:700;background:#f8fafc;'
            )
            footer = ""
            if len(_log) > 10:
                footer = (
                    f'<div style="padding:8px 14px;font-size:11px;color:#9ca3af;'
                    f'border-top:1px solid #f1f5f9;">Showing 10 most recent of '
                    f'{len(_log)} entries</div>'
                )
            st.markdown(
                '<div style="background:white;border-radius:14px;'
                'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);'
                'overflow:hidden;margin-bottom:8px;">'
                '<table style="width:100%;border-collapse:collapse;">'
                '<thead><tr>'
                f'<th style="{header_style}">Admin</th>'
                f'<th style="{header_style}">Backup File</th>'
                f'<th style="{header_style}">Type</th>'
                f'<th style="{header_style}">Date / Time</th>'
                f'<th style="{header_style}">Restore Status</th>'
                '</tr></thead>'
                f'<tbody>{rows_html}</tbody>'
                '</table>'
                f'{footer}'
                '</div>',
                unsafe_allow_html=True,
            )
    # ===== Data export log =====
    if os.path.exists(EXPORT_LOG_FILE):
        with open(EXPORT_LOG_FILE) as f:
            _elog = json.load(f)
        if _elog:
            st.markdown(
                '<div style="font-size:11px;color:#2563eb;font-weight:700;'
                'text-transform:uppercase;letter-spacing:1.2px;'
                'margin:20px 0 10px 0;border-left:3px solid #2563eb;'
                'padding-left:8px;">Data Export Log</div>',
                unsafe_allow_html=True,
            )
            e_rows = ""
            for entry in _elog[::-1][:10]:
                e_rows += (
                    '<tr>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#0f172a;'
                    f'border-top:1px solid #f1f5f9;">{entry.get("user_id","\u2014")}</td>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#0f172a;'
                    f'border-top:1px solid #f1f5f9;">{entry.get("export_type","\u2014")}</td>'
                    f'<td style="padding:9px 14px;font-size:12px;color:#475569;'
                    f'border-top:1px solid #f1f5f9;">{entry.get("created_at","\u2014")}</td>'
                    '</tr>'
                )
            e_header = (
                'padding:10px 14px;font-size:10px;color:#6b7280;'
                'text-transform:uppercase;letter-spacing:0.8px;'
                'text-align:left;font-weight:700;background:#f8fafc;'
            )
            e_footer = ""
            if len(_elog) > 10:
                e_footer = (
                    f'<div style="padding:8px 14px;font-size:11px;color:#9ca3af;'
                    f'border-top:1px solid #f1f5f9;">Showing 10 most recent of '
                    f'{len(_elog)} entries</div>'
                )
            st.markdown(
                '<div style="background:white;border-radius:14px;'
                'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);'
                'overflow:hidden;margin-bottom:8px;">'
                '<table style="width:100%;border-collapse:collapse;">'
                '<thead><tr>'
                f'<th style="{e_header}">User</th>'
                f'<th style="{e_header}">Export Type</th>'
                f'<th style="{e_header}">Date / Time</th>'
                '</tr></thead>'
                f'<tbody>{e_rows}</tbody>'
                '</table>'
                f'{e_footer}'
                '</div>',
                unsafe_allow_html=True,
            )
    
    # ===== ML Model Info =====
    st.markdown(
        '<div style="font-size:11px;color:#2563eb;font-weight:700;'
        'text-transform:uppercase;letter-spacing:1.2px;margin:20px 0 10px 0;'
        'border-left:3px solid #2563eb;padding-left:8px;">ML Model Information</div>',
        unsafe_allow_html=True,
    )

    risk_loaded = load_risk_model() is not None
    xray_loaded = load_xray_model() is not None

    st.markdown(
        f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">'
        f'<div style="background:white;padding:18px;border-radius:14px;'
        f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
        f'<div style="font-size:13px;font-weight:700;color:#0f172a;'
        f'margin-bottom:8px;">Risk Classifier</div>'
        f'<div style="font-size:12px;color:#475569;line-height:1.8;">'
        f'Model: Random Forest<br>'
        f'Features: 11 inputs<br>'
        f'Classes: Low / Medium / High<br>'
        f'Accuracy: ~73%<br>'
        f'Status: <span style="color:{"#10b981" if risk_loaded else "#ef4444"};'
        f'font-weight:600;">{"Loaded" if risk_loaded else "Not found"}</span>'
        f'</div></div>'
        f'<div style="background:white;padding:18px;border-radius:14px;'
        f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);">'
        f'<div style="font-size:13px;font-weight:700;color:#0f172a;'
        f'margin-bottom:8px;">X-Ray Classifier</div>'
        f'<div style="font-size:12px;color:#475569;line-height:1.8;">'
        f'Model: ResNet18 (CNN)<br>'
        f'Input: Knee X-ray image<br>'
        f'Classes: KL Grade 0-4<br>'
        f'Accuracy: ~80% (binary)<br>'
        f'Status: <span style="color:{"#10b981" if xray_loaded else "#ef4444"};'
        f'font-weight:600;">{"Loaded" if xray_loaded else "Not found"}</span>'
        f'</div></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# LEARN PAGE
# ============================================================
def render_learn():
    st.markdown(
        '<div style="font-size:26px;font-weight:800;color:#0f172a;'
        'margin-bottom:2px;">Learn About Knee Health</div>'
        '<div style="font-size:13px;color:#6b7280;margin-bottom:20px;">'
        'Curated videos and articles to help you understand and prevent '
        'knee osteoarthritis.</div>',
        unsafe_allow_html=True,
    )

    edu_items = load_education()

    if not edu_items:
        st.info("No educational resources available yet. Check back soon.")
        return

    # Display in a 2-column grid
    cols = st.columns(2)
    for i, item in enumerate(edu_items):
        col = cols[i % 2]
        type_color = "#ef4444" if item.get("type") == "Video" else "#2563eb"
        type_bg = "#fee2e2" if item.get("type") == "Video" else "#dbeafe"
        type_icon = "▶" if item.get("type") == "Video" else "📄"

        with col:
            st.markdown(
                f'<div style="background:white;padding:20px;border-radius:14px;'
                f'border:1px solid #e5e7eb;box-shadow:0 2px 8px rgba(0,0,0,0.04);'
                f'margin-bottom:16px;min-height:140px;">'
                f'<div style="display:inline-block;font-size:10px;'
                f'background:{type_bg};color:{type_color};padding:3px 10px;'
                f'border-radius:999px;font-weight:600;margin-bottom:10px;">'
                f'{type_icon} {item.get("type","Link")}</div>'
                f'<div style="font-size:16px;font-weight:700;color:#0f172a;'
                f'margin-bottom:6px;">{item["title"]}</div>'
                f'<div style="font-size:13px;color:#6b7280;line-height:1.5;'
                f'margin-bottom:12px;">{item.get("description","")}</div>'
                f'<a href="{item["url"]}" target="_blank" '
                f'style="font-size:13px;color:#2563eb;font-weight:600;'
                f'text-decoration:none;">Open resource &rarr;</a>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ============================================================
# MAIN ROUTING
# ============================================================
if not st.session_state.logged_in:
    if st.session_state.show_auth:
        render_auth_form()
    else:
        render_landing_page()
else:
    render_header()
    if st.session_state.user_data.get("is_admin"):
        render_admin()
    elif st.session_state.page == "home":
        render_home()
    elif st.session_state.page == "dashboard":
        render_dashboard()
    elif st.session_state.page == "learn":
        render_learn()
    elif st.session_state.page == "chatbot":
        render_chatbot()