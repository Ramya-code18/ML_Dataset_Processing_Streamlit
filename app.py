import os, zipfile, uuid, json, warnings, sqlite3, io, base64, random
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import bcrypt

warnings.filterwarnings("ignore")

import sys, asyncio
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(BASE_DIR, "models")
UPLOAD_DIR     = os.path.join(BASE_DIR, "uploads")
GAME_IMGS_DIR  = os.path.join(BASE_DIR, "game_images")
DB_PATH        = os.path.join(BASE_DIR, "users.db")
MODEL_PATH     = os.path.join(MODEL_DIR, "image_model.pkl")
LABELS_PATH    = os.path.join(MODEL_DIR, "image_labels.json")
TAB_MODEL_PATH = os.path.join(MODEL_DIR, "tabular_model.pkl")
TAB_META_PATH  = os.path.join(MODEL_DIR, "tabular_meta.json")
DATASET_META   = os.path.join(MODEL_DIR, "dataset_meta.json")

for d in (MODEL_DIR, UPLOAD_DIR, GAME_IMGS_DIR):
    os.makedirs(d, exist_ok=True)

IMG_SIZE   = (128, 128)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

# ════════════════════════════════════════════════════════════════════════
# THEME ENGINE
# ════════════════════════════════════════════════════════════════════════

# Keyword → theme mapping
THEME_MAP = {
    # Fruit / food
    "apple":    "fruit",  "orange": "fruit", "banana": "fruit",
    "mango":    "fruit",  "grape":  "fruit", "fruit":  "fruit",
    "food":     "fruit",  "vegetable": "fruit",
    # Animals
    "dog":      "animal", "cat":    "animal", "bird":  "animal",
    "animal":   "animal", "pet":    "animal", "fish":  "animal",
    # Medical
    "xray":     "medical","chest":  "medical","lung":  "medical",
    "tumor":    "medical","cancer": "medical","medical":"medical",
    # Employee / HR
    "employee": "employee","salary":"employee","hr":    "employee",
    "attrition":"employee","department":"employee","hire":"employee",
    "staff":    "employee","workforce":"employee","job":  "employee",
    # Space / sci
    "galaxy":   "space",  "star":   "space",  "planet":"space",
    "space":    "space",  "cosmos": "space",
    # Nature
    "flower":   "nature", "plant":  "nature", "tree":  "nature",
    "nature":   "nature", "leaf":   "nature",
    # Default
}

THEMES = {
    "fruit": {
        "name": "🍎 Fruit Garden",
        "bg1": "#1a4a1a", "bg2": "#0d2b0d",
        "accent": "#4caf50", "accent2": "#ff9800",
        "particles": "fruit",   # 🍎🍊🍋🍇🫐
        "sidebar_bg": "linear-gradient(180deg,#2e7d32,#1b5e20)",
    },
    "animal": {
        "name": "🐾 Wildlife",
        "bg1": "#3e2723", "bg2": "#1c0f0a",
        "accent": "#ff8f00", "accent2": "#6d4c41",
        "particles": "animal",
        "sidebar_bg": "linear-gradient(180deg,#4e342e,#3e2723)",
    },
    "medical": {
        "name": "🏥 Medical",
        "bg1": "#0d2137", "bg2": "#050e1a",
        "accent": "#00bcd4", "accent2": "#0288d1",
        "particles": "medical",
        "sidebar_bg": "linear-gradient(180deg,#01579b,#0d2137)",
    },
    "employee": {
        "name": "💼 Corporate",
        "bg1": "#1a237e", "bg2": "#0d1442",
        "accent": "#5c6bc0", "accent2": "#7986cb",
        "particles": "employee",
        "sidebar_bg": "linear-gradient(180deg,#283593,#1a237e)",
    },
    "space": {
        "name": "🌌 Space",
        "bg1": "#0a0a1a", "bg2": "#000008",
        "accent": "#7c4dff", "accent2": "#e040fb",
        "particles": "space",
        "sidebar_bg": "linear-gradient(180deg,#311b92,#1a0050)",
    },
    "nature": {
        "name": "🌿 Nature",
        "bg1": "#1b2f1b", "bg2": "#0a1a0a",
        "accent": "#66bb6a", "accent2": "#26a69a",
        "particles": "nature",
        "sidebar_bg": "linear-gradient(180deg,#2e7d32,#1b5e20)",
    },
    "default": {
        "name": "🧠 ML Platform",
        "bg1": "#1a1a2e", "bg2": "#0f0f1a",
        "accent": "#5c6bc0", "accent2": "#7986cb",
        "particles": "default",
        "sidebar_bg": "linear-gradient(180deg,#3949ab,#5c6bc0)",
    },
}

PARTICLE_SETS = {
    "fruit":    ["🍎","🍊","🍋","🍇","🫐","🍓","🍑","🥭"],
    "animal":   ["🐶","🐱","🐦","🦊","🐻","🦁","🐯","🦋"],
    "medical":  ["💊","🧬","🩺","❤️","🔬","🩻","💉","🧪"],
    "employee": ["💼","👔","📊","📈","🏢","💰","📋","🤝"],
    "space":    ["⭐","🌟","💫","🪐","🌙","☄️","🌌","✨"],
    "nature":   ["🌿","🌸","🍃","🌺","🌻","🌲","🍀","🌾"],
    "default":  ["⚡","🔷","◆","●","▲","✦","❖","◉"],
}


def detect_theme(keywords):
    """Match a list of string keywords to a theme."""
    for kw in keywords:
        kw_lower = kw.lower().strip()
        if kw_lower in THEME_MAP:
            return THEME_MAP[kw_lower]
        # partial match
        for key, theme in THEME_MAP.items():
            if key in kw_lower or kw_lower in key:
                return theme
    return "default"


def get_current_theme():
    if os.path.exists(DATASET_META):
        with open(DATASET_META) as f:
            meta = json.load(f)
        return THEMES.get(meta.get("theme", "default"), THEMES["default"]), meta
    return THEMES["default"], {}


def inject_theme(theme):
    """Inject animated particle background + theme CSS."""
    particles = PARTICLE_SETS[theme["particles"]]
    bg1, bg2  = theme["bg1"], theme["bg2"]
    accent    = theme["accent"]
    sidebar   = theme["sidebar_bg"]

    # Build 25 floating particles
    particle_css = ""
    particle_html = ""
    for i in range(25):
        emoji = random.choice(particles)
        left  = random.randint(0, 100)
        delay = round(random.uniform(0, 18), 1)
        dur   = round(random.uniform(10, 25), 1)
        size  = random.randint(16, 38)
        particle_css += f"""
        .p{i} {{
            left: {left}%;
            font-size: {size}px;
            animation-delay: {delay}s;
            animation-duration: {dur}s;
        }}"""
        particle_html += f'<div class="particle p{i}">{emoji}</div>'

    st.markdown(f"""
<style>
/* ── Page background ── */
.stApp {{
    background: linear-gradient(135deg, {bg1} 0%, {bg2} 100%);
    min-height: 100vh;
}}

/* ── Particle container ── */
#particle-container {{
    position: fixed; top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
    z-index: 0; overflow: hidden;
}}
.particle {{
    position: absolute;
    bottom: -60px;
    animation: floatUp linear infinite;
    opacity: 0.18;
    user-select: none;
}}
@keyframes floatUp {{
    0%   {{ transform: translateY(0)   rotate(0deg);   opacity: 0; }}
    10%  {{ opacity: 0.18; }}
    90%  {{ opacity: 0.18; }}
    100% {{ transform: translateY(-110vh) rotate(360deg); opacity: 0; }}
}}
{particle_css}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: {sidebar} !important;
}}
[data-testid="stSidebar"] * {{ color:#fff !important; }}
[data-testid="stSidebarUserContent"] hr {{ border-color:rgba(255,255,255,.25); }}

/* ── Content over particles ── */
[data-testid="stAppViewContainer"] > .main {{
    position: relative; z-index: 1;
}}
[data-testid="block-container"] {{
    position: relative; z-index: 1;
}}

/* ── Text ── */
.stMarkdown, .stMarkdown p, h1, h2, h3, h4, label,
div[data-testid="stText"], .stRadio label {{
    color: #e8eaf6 !important;
}}
h1 {{ color: #fff !important; font-weight: 800 !important; }}

/* ── Cards / inputs ── */
.stTextInput input, .stNumberInput input,
.stSelectbox > div > div, .stTextArea textarea {{
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: #fff !important;
    border-radius: 8px !important;
}}

/* ── Metrics ── */
div[data-testid="metric-container"] {{
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
    color: #fff !important;
}}
div[data-testid="metric-container"] * {{ color:#fff !important; }}

/* ── Dataframe ── */
.stDataFrame {{ background: rgba(255,255,255,0.06) !important; border-radius:10px; }}

/* ── Section header ── */
.section-header {{
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.2);
    color: white !important;
    padding: 12px 20px;
    border-radius: 12px;
    font-size: 1.15rem;
    font-weight: 700;
    margin-bottom: 1.2rem;
}}

/* ── Result box ── */
.result-box {{
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.25);
    border-left: 5px solid {accent};
    border-radius: 14px;
    padding: 22px 26px;
    margin-top: 1rem;
    color: #fff !important;
}}
.result-box * {{ color: #fff !important; }}

/* ── Auth card ── */
.auth-card {{
    max-width: 440px; margin: 50px auto;
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 20px;
    padding: 40px;
}}
.auth-logo {{
    text-align: center; font-size: 2.2rem;
    font-weight: 800; color: #fff; margin-bottom: 4px;
}}
.auth-subtitle {{ text-align: center; color: rgba(255,255,255,.6); margin-bottom: 26px; }}

/* ── Pill ── */
.pill {{
    display: inline-block;
    background: {accent};
    color: white !important;
    border-radius: 20px;
    padding: 3px 14px;
    font-size: .82rem;
    font-weight: 600; margin: 2px;
}}

/* ── User badge ── */
.user-badge {{
    background: rgba(255,255,255,0.15);
    border-radius: 10px; padding: 10px 14px;
    margin-bottom: 12px; font-weight: 600;
    border: 1px solid rgba(255,255,255,0.2);
}}

/* ── Buttons ── */
.stButton > button {{
    background: {accent} !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 2rem !important;
    transition: all .2s !important;
}}
.stButton > button:hover {{
    opacity: 0.85 !important;
    transform: translateY(-1px) !important;
}}

/* ── Game specific ── */
.game-card {{
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 16px;
    padding: 24px;
    margin: 8px 0;
    transition: transform .2s;
}}
.game-card:hover {{ transform: translateY(-3px); }}
.score-badge {{
    background: {accent};
    color: white !important;
    border-radius: 50px;
    padding: 6px 20px;
    font-weight: 800;
    font-size: 1.1rem;
    display: inline-block;
}}
.correct-flash {{ border: 2px solid #4caf50 !important; }}
.wrong-flash   {{ border: 2px solid #f44336 !important; }}
</style>

<div id="particle-container">{particle_html}</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# DATABASE / AUTH
# ════════════════════════════════════════════════════════════════════════

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        conn.commit()

init_db()

def register_user(username, email, password):
    pw_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    try:
        with get_db() as conn:
            conn.execute("INSERT INTO users (username,email,password) VALUES (?,?,?)",
                         (username.strip(), email.strip().lower(), pw_hash))
            conn.commit()
        return True, "Account created! Please log in."
    except sqlite3.IntegrityError as e:
        return False, "Username already taken." if "username" in str(e) else "Email already registered."

def verify_user(username, password):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE username=?", (username.strip(),)).fetchone()
    if row and bcrypt.checkpw(password.encode(), row["password"].encode()):
        return True, dict(row)
    return False, None


# ════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="ML Platform", page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")

# Apply current theme immediately (before anything renders)
current_theme, ds_meta = get_current_theme()
inject_theme(current_theme)

# Session state defaults
for k, v in [("logged_in", False), ("user", None), ("auth_page", "login"),
              ("game_state", None), ("game_score", 0), ("game_total", 0), ("game_q_num", 0),
              ("game_streak", 0), ("emp_game_state", None),
              ("emp_score", 0), ("emp_total", 0), ("emp_streak", 0)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ════════════════════════════════════════════════════════════════════════
# AUTH PAGES
# ════════════════════════════════════════════════════════════════════════

def show_login():
    st.markdown('<div class="auth-card">', unsafe_allow_html=True)
    st.markdown('<div class="auth-logo">🧠 ML Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="auth-subtitle">Sign in to your account</div>', unsafe_allow_html=True)
    username = st.text_input("Username", key="lu", placeholder="Enter username")
    password = st.text_input("Password", type="password", key="lp", placeholder="Password")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Sign In", use_container_width=True):
            if not username or not password:
                st.error("Fill in all fields.")
            else:
                ok, user = verify_user(username, password)
                if ok:
                    st.session_state.logged_in = True
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
    with c2:
        if st.button("Register →", use_container_width=True):
            st.session_state.auth_page = "register"; st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

def show_register():
    st.markdown('<div class="auth-card">', unsafe_allow_html=True)
    st.markdown('<div class="auth-logo">🧠 Create Account</div>', unsafe_allow_html=True)
    st.markdown('<div class="auth-subtitle">Join ML Platform</div>', unsafe_allow_html=True)
    username = st.text_input("Username", key="ru", placeholder="Choose a username")
    email    = st.text_input("Email",    key="re", placeholder="your@email.com")
    password = st.text_input("Password", type="password", key="rp", placeholder="Min 6 chars")
    confirm  = st.text_input("Confirm Password", type="password", key="rc", placeholder="Repeat")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Create Account", use_container_width=True):
            if not all([username, email, password, confirm]):
                st.error("All fields required.")
            elif len(password) < 6:
                st.error("Password must be ≥ 6 characters.")
            elif password != confirm:
                st.error("Passwords don't match.")
            else:
                ok, msg = register_user(username, email, password)
                if ok:
                    st.success(msg)
                    st.session_state.auth_page = "login"; st.rerun()
                else:
                    st.error(msg)
    with c2:
        if st.button("← Back to Login", use_container_width=True):
            st.session_state.auth_page = "login"; st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

if not st.session_state.logged_in:
    if st.session_state.auth_page == "login": show_login()
    else: show_register()
    st.stop()


# ════════════════════════════════════════════════════════════════════════
# ML HELPERS
# ════════════════════════════════════════════════════════════════════════

def find_class_root(base_dir):
    def has_images(d):
        return any(os.path.splitext(f)[1].lower() in IMAGE_EXTS for f in os.listdir(d))
    def subdirs(d):
        return [os.path.join(d, x) for x in os.listdir(d)
                if os.path.isdir(os.path.join(d, x)) and not x.startswith((".", "__"))]
    queue = [base_dir]
    while queue:
        cur = queue.pop(0)
        subs = subdirs(cur)
        if len([s for s in subs if has_images(s)]) >= 2: return cur
        if len(subs) == 1: queue.append(subs[0])
    return base_dir

def detect_zip_contents(extract_dir):
    csvs, imgs = [], []
    for root, _, files in os.walk(extract_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            full = os.path.join(root, f)
            if ext == ".csv": csvs.append(full)
            elif ext in IMAGE_EXTS: imgs.append(full)
    if imgs:  return "image",   imgs
    if csvs:  return "tabular", csvs
    return "unknown", []

def extract_zip(uploaded_file):
    uid = str(uuid.uuid4())[:8]
    zip_path = os.path.join(UPLOAD_DIR, f"{uid}.zip")
    with open(zip_path, "wb") as f: f.write(uploaded_file.read())
    extract_dir = os.path.join(UPLOAD_DIR, f"{uid}_extracted")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in zf.namelist():
            if m.startswith("/") or ".." in m: raise ValueError("Unsafe ZIP paths.")
        zf.extractall(extract_dir)
    os.remove(zip_path)
    return extract_dir

def img_to_features(img_array):
    """Convert H×W×3 float32 array to a flat feature vector.
    Uses colour histogram + resized pixel values (fast, no TF needed).
    """
    # Colour histograms per channel (32 bins each → 96 values)
    hists = []
    for ch in range(3):
        h, _ = np.histogram(img_array[:, :, ch], bins=32, range=(0, 1))
        hists.append(h.astype(np.float32) / (h.sum() + 1e-8))
    # Downsampled pixels: resize to 32×32 → 3072 values
    small = np.array(
        Image.fromarray((img_array * 255).astype(np.uint8)).resize((32, 32)),
        dtype=np.float32
    ) / 255.0
    return np.concatenate(hists + [small.flatten()])

def build_image_dataset(extract_dir):
    class_root = find_class_root(extract_dir)
    class_dirs = sorted([d for d in os.listdir(class_root)
                         if os.path.isdir(os.path.join(class_root, d))
                         and not d.startswith((".", "__"))])
    X, y, paths = [], [], []
    for idx, cls in enumerate(class_dirs):
        for fname in os.listdir(os.path.join(class_root, cls)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS: continue
            try:
                fpath = os.path.join(class_root, cls, fname)
                img_arr = np.array(
                    Image.open(fpath).convert("RGB").resize(IMG_SIZE),
                    dtype=np.float32
                ) / 255.0
                X.append(img_to_features(img_arr))
                y.append(idx)
                paths.append(fpath)
            except Exception: pass
    return np.array(X), np.array(y), class_dirs, paths

def save_game_images(paths, labels, class_names, n=40):
    """Copy a sample of images to game_images/ for the quiz game."""
    import shutil
    shutil.rmtree(GAME_IMGS_DIR, ignore_errors=True)
    os.makedirs(GAME_IMGS_DIR, exist_ok=True)
    saved = []
    indices = list(range(len(paths)))
    random.shuffle(indices)
    for i in indices[:n]:
        src  = paths[i]
        ext  = os.path.splitext(src)[1]
        dest = os.path.join(GAME_IMGS_DIR, f"{i}{ext}")
        shutil.copy2(src, dest)
        saved.append({"path": dest, "label": class_names[labels[i]]})
    with open(os.path.join(GAME_IMGS_DIR, "index.json"), "w") as f:
        json.dump(saved, f)

def predict_image(img_bytes):
    import pickle
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained image model. Upload a ZIP dataset first.")
    with open(MODEL_PATH, "rb") as f: bundle = pickle.load(f)
    model, class_names, scaler = bundle["model"], bundle["class_names"], bundle["scaler"]
    img_arr = np.array(
        Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE),
        dtype=np.float32
    ) / 255.0
    feat = scaler.transform([img_to_features(img_arr)])
    proba = model.predict_proba(feat)[0]
    idx   = int(np.argmax(proba))
    return class_names[idx], float(proba[idx])

def infer_task(df, target_col):
    col = df[target_col]
    if col.dtype == object: return "classification"
    nu, nr = col.nunique(), len(col)
    if nu <= 20 and (nu / nr < 0.3 or nu <= 5): return "classification"
    return "regression"

def train_tabular_model(df, target_col):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, r2_score
    import pickle
    df = df.dropna()
    feature_cols = [c for c in df.columns if c != target_col]
    encoders = {}
    df_enc = df.copy()
    for col in df_enc.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le
    X = StandardScaler().fit(df_enc[feature_cols].values)
    scaler = X; X = scaler.transform(df_enc[feature_cols].values)
    y_raw = df_enc[target_col].values
    task = infer_task(df, target_col)
    target_encoder = None
    if task == "classification":
        if df[target_col].dtype == object:
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(y_raw.astype(str))
        else: y = y_raw.astype(int)
        model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    else:
        y = y_raw.astype(float)
        model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_tr, y_tr)
    if task == "classification":
        score_label, score_fmt = "Val Accuracy", f"{accuracy_score(y_val, model.predict(X_val))*100:.2f}%"
    else:
        score_label, score_fmt = "Val R²", str(round(r2_score(y_val, model.predict(X_val)), 4))
    importances = dict(zip(feature_cols, model.feature_importances_.tolist()))
    bundle = dict(model=model, scaler=scaler, encoders=encoders,
                  target_encoder=target_encoder, feature_cols=feature_cols,
                  target_col=target_col, task=task)
    with open(TAB_MODEL_PATH, "wb") as f: pickle.dump(bundle, f)
    meta = dict(feature_cols=feature_cols, target_col=target_col, task=task,
                score_label=score_label, score_fmt=score_fmt,
                importances=importances, n_samples=len(df), n_features=len(feature_cols))
    with open(TAB_META_PATH, "w") as f: json.dump(meta, f)
    return meta

def predict_tabular(input_dict):
    import pickle
    if not os.path.exists(TAB_MODEL_PATH): raise FileNotFoundError("No tabular model.")
    with open(TAB_MODEL_PATH, "rb") as f: bundle = pickle.load(f)
    model, scaler = bundle["model"], bundle["scaler"]
    encoders, te  = bundle["encoders"], bundle["target_encoder"]
    feature_cols, task = bundle["feature_cols"], bundle["task"]
    row = []
    for col in feature_cols:
        val = input_dict.get(col, 0)
        if col in encoders:
            try: val = encoders[col].transform([str(val)])[0]
            except: val = 0
        try: row.append(float(val))
        except: row.append(0.0)
    X = scaler.transform([row])
    pred = model.predict(X)[0]
    if task == "classification":
        label = te.inverse_transform([int(pred)])[0] if te else str(pred)
        conf  = float(max(model.predict_proba(X)[0]))
        return {"task": "classification", "label": label, "confidence": conf}
    return {"task": "regression", "value": round(float(pred), 4)}


# ════════════════════════════════════════════════════════════════════════
# GAME 1 — IMAGE QUIZ
# ════════════════════════════════════════════════════════════════════════

def img_to_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def show_image_quiz(class_names):
    idx_path = os.path.join(GAME_IMGS_DIR, "index.json")
    if not os.path.exists(idx_path):
        st.warning("No game images found. Re-upload your dataset to enable the game.")
        return

    with open(idx_path) as f:
        all_items = json.load(f)

    if len(all_items) < 4:
        st.warning("Need at least 4 images for the quiz.")
        return

    # ── Init / next question ──────────────────────────────────────────
    if (st.session_state.game_state is None or
            st.session_state.game_state.get("answered")):
        item    = random.choice(all_items)
        # Generate 4 options (always include correct)
        wrong   = [c for c in class_names if c != item["label"]]
        options = [item["label"]] + random.sample(wrong, min(3, len(wrong)))
        # Pad with duplicates if <4 classes
        while len(options) < 4:
            options.append(random.choice(class_names))
        random.shuffle(options)
        st.session_state.game_q_num += 1
        st.session_state.game_state = {
            "item":     item,
            "options":  options,
            "answered": False,
            "correct":  None,
            "key_seed": str(uuid.uuid4())[:8],
        }

    gs = st.session_state.game_state

    # ── Header ───────────────────────────────────────────────────────
    st.markdown("---")
    h1, h2, h3 = st.columns(3)
    h1.markdown(f'<div class="score-badge">🏆 Score: {st.session_state.game_score}/{st.session_state.game_total}</div>', unsafe_allow_html=True)
    h2.markdown(f'<div class="score-badge" style="background:#ff9800;">🔥 Streak: {st.session_state.game_streak}</div>', unsafe_allow_html=True)
    accuracy = (st.session_state.game_score / st.session_state.game_total * 100) if st.session_state.game_total else 0
    h3.markdown(f'<div class="score-badge" style="background:#4caf50;">🎯 Accuracy: {accuracy:.0f}%</div>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Question ─────────────────────────────────────────────────────
    st.markdown("### 🤔 What fruit is this?")
    col_img, col_opts = st.columns([1, 1])

    with col_img:
        try:
            b64 = img_to_b64(gs["item"]["path"])
            ext = os.path.splitext(gs["item"]["path"])[1].lstrip(".")
            mime = "jpeg" if ext in ("jpg","jpeg") else ext
            st.markdown(f"""
            <div style="border-radius:16px;overflow:hidden;box-shadow:0 8px 32px rgba(0,0,0,.4);">
                <img src="data:image/{mime};base64,{b64}"
                     style="width:100%;border-radius:16px;" />
            </div>""", unsafe_allow_html=True)
        except Exception:
            st.error("Could not load image.")

    with col_opts:
        st.markdown("<br>", unsafe_allow_html=True)
        if not gs["answered"]:
            for opt in gs["options"]:
                emoji = "🍎" if "apple" in opt.lower() else "🍊" if "orange" in opt.lower() else "🌿"
                if st.button(f"{emoji}  {opt.upper()}", key=f"opt_{gs['key_seed']}_{opt}", use_container_width=True):
                    correct = (opt == gs["item"]["label"])
                    gs["answered"] = True
                    gs["correct"]  = correct
                    st.session_state.game_total += 1
                    if correct:
                        st.session_state.game_score  += 1
                        st.session_state.game_streak += 1
                    else:
                        st.session_state.game_streak = 0
                    st.rerun()
        else:
            # Show result
            if gs["correct"]:
                st.markdown("""
                <div style="text-align:center;padding:20px;">
                    <div style="font-size:4rem;">🎉</div>
                    <div style="color:#4caf50;font-size:1.5rem;font-weight:800;">CORRECT!</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="text-align:center;padding:20px;">
                    <div style="font-size:4rem;">😞</div>
                    <div style="color:#f44336;font-size:1.5rem;font-weight:800;">WRONG!</div>
                    <div style="color:rgba(255,255,255,.7);margin-top:8px;">
                        It was: <strong style="color:#fff">{gs['item']['label'].upper()}</strong>
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➡️ Next Question", use_container_width=True):
                st.rerun()

    # ── Milestone messages ────────────────────────────────────────────
    if st.session_state.game_streak >= 5:
        st.success(f"🔥 {st.session_state.game_streak} in a row! You're on fire!")
    if st.session_state.game_total > 0 and st.session_state.game_total % 10 == 0:
        st.balloons()

    # Reset button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Reset Game"):
        st.session_state.game_score  = 0
        st.session_state.game_total  = 0
        st.session_state.game_streak = 0
        st.session_state.game_state  = None
        st.session_state.game_q_num  = 0
        st.rerun()


# ════════════════════════════════════════════════════════════════════════
# GAME 2 — EMPLOYEE ATTRITION CHALLENGE
# ════════════════════════════════════════════════════════════════════════

def show_attrition_game():
    if not os.path.exists(TAB_META_PATH) or not os.path.exists(TAB_MODEL_PATH):
        st.warning("No employee model trained yet. Upload a dataset first.")
        return

    with open(TAB_META_PATH) as f: meta = json.load(f)
    import pickle
    with open(TAB_MODEL_PATH, "rb") as f: bundle = pickle.load(f)

    feature_cols = meta["feature_cols"]
    target_col   = meta["target_col"]

    # We need the original data for game rows — store a sample at train time
    sample_path = os.path.join(MODEL_DIR, "game_sample.json")
    if not os.path.exists(sample_path):
        st.warning("Game data not available. Please re-upload your employee dataset to enable the game.")
        return

    with open(sample_path) as f:
        game_rows = json.load(f)

    if len(game_rows) < 2:
        st.warning("Not enough employee records for the game.")
        return

    # ── Init / next round ─────────────────────────────────────────────
    if (st.session_state.emp_game_state is None or
            st.session_state.emp_game_state.get("answered")):
        row = random.choice(game_rows)
        st.session_state.emp_game_state = {
            "row":      row,
            "answered": False,
            "correct":  None,
        }

    gs  = st.session_state.emp_game_state
    row = gs["row"]

    # ── Header ───────────────────────────────────────────────────────
    st.markdown("---")
    h1, h2, h3 = st.columns(3)
    h1.markdown(f'<div class="score-badge">🏆 Score: {st.session_state.emp_score}/{st.session_state.emp_total}</div>', unsafe_allow_html=True)
    h2.markdown(f'<div class="score-badge" style="background:#5c6bc0;">🔥 Streak: {st.session_state.emp_streak}</div>', unsafe_allow_html=True)
    acc = (st.session_state.emp_score / st.session_state.emp_total * 100) if st.session_state.emp_total else 0
    h3.markdown(f'<div class="score-badge" style="background:#7986cb;">🎯 Accuracy: {acc:.0f}%</div>', unsafe_allow_html=True)
    st.markdown("---")

    # ── Employee profile card ─────────────────────────────────────────
    st.markdown("### 👔 Will this employee leave the company?")
    st.markdown("Study the employee profile and predict if they'll stay or go.")

    # Show 6–8 most interesting features
    display_features = {k: v for k, v in row.items()
                        if k != target_col and k != "__true_label__"}
    keys = list(display_features.keys())[:8]

    card_cols = st.columns(4)
    icons = ["👤","💼","💰","🏢","⏱️","📅","🎓","⭐"]
    for i, key in enumerate(keys):
        with card_cols[i % 4]:
            st.markdown(f"""
            <div class="game-card" style="text-align:center;">
                <div style="font-size:1.6rem;">{icons[i % len(icons)]}</div>
                <div style="font-size:.75rem;color:rgba(255,255,255,.6);margin-top:4px;">{key}</div>
                <div style="font-weight:700;font-size:1rem;margin-top:2px;">{display_features[key]}</div>
            </div>""", unsafe_allow_html=True)

    true_label = str(row.get("__true_label__", "")).lower()

    st.markdown("<br>", unsafe_allow_html=True)
    if not gs["answered"]:
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🚪 Leaves (Yes)", use_container_width=True, key="emp_yes"):
                guess = "yes"
                correct = guess in true_label or true_label in ("1","yes","true","left")
                gs["answered"] = True; gs["correct"] = correct
                st.session_state.emp_total += 1
                if correct: st.session_state.emp_score += 1; st.session_state.emp_streak += 1
                else: st.session_state.emp_streak = 0
                st.rerun()
        with c2:
            if st.button("🏢 Stays (No)", use_container_width=True, key="emp_no"):
                guess = "no"
                correct = guess in true_label or true_label in ("0","no","false","stayed")
                gs["answered"] = True; gs["correct"] = correct
                st.session_state.emp_total += 1
                if correct: st.session_state.emp_score += 1; st.session_state.emp_streak += 1
                else: st.session_state.emp_streak = 0
                st.rerun()
    else:
        actual_display = true_label.upper()
        if gs["correct"]:
            st.markdown(f"""
            <div style="text-align:center;padding:20px;">
                <div style="font-size:3.5rem;">🎉</div>
                <div style="color:#4caf50;font-size:1.4rem;font-weight:800;">CORRECT!</div>
                <div style="color:rgba(255,255,255,.7);margin-top:6px;">
                    The employee actually: <strong style="color:#fff">{actual_display}</strong>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="text-align:center;padding:20px;">
                <div style="font-size:3.5rem;">😬</div>
                <div style="color:#f44336;font-size:1.4rem;font-weight:800;">WRONG!</div>
                <div style="color:rgba(255,255,255,.7);margin-top:6px;">
                    The employee actually: <strong style="color:#fff">{actual_display}</strong>
                </div>
            </div>""", unsafe_allow_html=True)

        # Also show what the ML model predicted
        try:
            ml_result = predict_tabular(row)
            if ml_result["task"] == "classification":
                ml_label = str(ml_result["label"])
                ml_conf  = ml_result["confidence"]
                st.markdown(f"""
                <div style="text-align:center;margin-top:8px;
                            padding:10px;background:rgba(255,255,255,.07);border-radius:10px;">
                    🤖 <em>ML model predicted:</em>
                    <strong style="color:#7986cb;"> {ml_label}</strong>
                    <span style="color:rgba(255,255,255,.5);"> ({ml_conf:.0%} confidence)</span>
                </div>""", unsafe_allow_html=True)
        except Exception:
            pass

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("➡️ Next Employee", use_container_width=True):
            st.rerun()

    if st.session_state.emp_streak >= 5:
        st.success(f"🔥 {st.session_state.emp_streak} correct in a row! HR expert!")
    if st.session_state.emp_total > 0 and st.session_state.emp_total % 10 == 0:
        st.balloons()

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Reset Game"):
        st.session_state.emp_score = 0; st.session_state.emp_total = 0
        st.session_state.emp_streak = 0; st.session_state.emp_game_state = None
        st.rerun()


# ════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════

with st.sidebar:
    user = st.session_state.user
    st.markdown(f'<div class="user-badge">👤 {user["username"]}</div>', unsafe_allow_html=True)
    st.markdown(f"**Theme:** {current_theme['name']}")
    st.markdown("---")

    # Build nav options based on what's trained
    nav_options = ["🏠 Home", "📁 Upload & Train", "🔮 Predict"]
    if ds_meta.get("type") == "image":
        nav_options.append("🎮 Image Quiz Game")
    elif ds_meta.get("type") == "employee":
        nav_options.append("🎮 Attrition Challenge")

    page = st.radio("Navigation", nav_options, label_visibility="collapsed")
    st.markdown("---")

    img_ready = os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)
    tab_ready = os.path.exists(TAB_MODEL_PATH) and os.path.exists(TAB_META_PATH)
    st.markdown("**Model Status**")
    st.markdown(f"{'✅' if img_ready else '❌'} Image model\n\n{'✅' if tab_ready else '❌'} Tabular model")
    if img_ready:
        with open(LABELS_PATH) as f: st.markdown(f"*Classes: {', '.join(json.load(f))}*")
    if tab_ready:
        with open(TAB_META_PATH) as f:
            tm = json.load(f)
        st.markdown(f"*Target: `{tm['target_col']}`  \nTask: {tm['task']}*")
    st.markdown("---")
    if st.button("🚪 Logout"):
        for k in ["logged_in","user","auth_page","game_state","game_score",
                  "game_total","game_streak","emp_game_state","emp_score",
                  "emp_total","emp_streak"]:
            st.session_state[k] = [False,None,"login",None,0,0,0,None,0,0,0][
                ["logged_in","user","auth_page","game_state","game_score",
                 "game_total","game_streak","emp_game_state","emp_score",
                 "emp_total","emp_streak"].index(k)]
        st.rerun()


# ════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":
    st.markdown(f"# {current_theme['name']}")
    st.markdown(f"Welcome back, **{user['username']}**!")
    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 📦 Upload")
        st.markdown("ZIP of images with class sub-folders, or a CSV / ZIP with CSV.")
    with c2:
        st.markdown("### ⚙️ Train")
        st.markdown("CNN for images. Random Forest for tabular. Auto-detects theme.")
    with c3:
        st.markdown("### 🎮 Play")
        st.markdown("Image dataset → **Quiz Game**. Employee dataset → **Attrition Challenge**.")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🖼️ Image ZIP layout**")
        st.code("dataset.zip\n└── fruit dataset/\n    ├── apple/\n    │   └── img1.jpg\n    └── orange/\n        └── img1.jpg", language="text")
    with col2:
        st.markdown("**📊 Employee CSV example**")
        st.code("Age, Department, Salary, YearsAtCompany, Attrition\n 35, Sales,     60000, 5,              Yes\n 28, IT,        75000, 2,              No", language="text")


# ════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD & TRAIN
# ════════════════════════════════════════════════════════════════════════

elif page == "📁 Upload & Train":
    st.markdown('<div class="section-header">📁 Upload & Train</div>', unsafe_allow_html=True)
    upload_type = st.radio("What are you uploading?",
                           ["🖼️ Image dataset (ZIP)", "📊 CSV file", "📦 ZIP containing CSV"],
                           horizontal=True)

    # ── IMAGE ─────────────────────────────────────────────────────────
    if upload_type == "🖼️ Image dataset (ZIP)":
        st.info("ZIP must contain class sub-folders (e.g. `apple/`, `orange/`). A wrapper folder is fine.")
        uploaded = st.file_uploader("Upload image ZIP", type=["zip"])
        if uploaded:
            if st.button("🚀 Train Image Model"):
                with st.spinner("Extracting ZIP…"):
                    try:
                        extract_dir = extract_zip(uploaded)
                        dtype, _ = detect_zip_contents(extract_dir)
                        if dtype != "image": st.error("No image files found."); st.stop()
                    except Exception as e:
                        st.error(f"ZIP error: {e}"); st.stop()

                progress = st.progress(0, text="Extracting image features…")
                try:
                    import pickle
                    from sklearn.svm import SVC
                    from sklearn.preprocessing import StandardScaler, LabelEncoder
                    from sklearn.model_selection import train_test_split
                    from sklearn.metrics import accuracy_score

                    progress.progress(10, text="Loading images…")
                    X, y, class_names, paths = build_image_dataset(extract_dir)
                    if len(X) == 0: st.error("No images found."); st.stop()

                    # Detect theme from class names
                    theme_key = detect_theme(class_names + [uploaded.name])
                    with open(DATASET_META, "w") as f:
                        json.dump({"type":"image","theme":theme_key,
                                   "class_names":class_names}, f)

                    # Save game images
                    save_game_images(paths, y, class_names)

                    progress.progress(40, text="Scaling features…")
                    perm = np.random.permutation(len(X))
                    X, y = X[perm], y[perm]
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X)

                    split = max(1, int(0.8 * len(X)))
                    X_tr, X_val = X_scaled[:split], X_scaled[split:]
                    y_tr, y_val = y[:split], y[split:]

                    progress.progress(60, text="Training SVM classifier…")
                    mdl = SVC(kernel="rbf", C=10, gamma="scale",
                              probability=True, random_state=42)
                    mdl.fit(X_tr, y_tr)

                    train_acc = accuracy_score(y_tr, mdl.predict(X_tr))
                    val_acc   = accuracy_score(y_val, mdl.predict(X_val)) if len(X_val) else None

                    progress.progress(90, text="Saving model…")
                    bundle = {"model": mdl, "class_names": class_names, "scaler": scaler}
                    with open(MODEL_PATH, "wb") as f: pickle.dump(bundle, f)
                    with open(LABELS_PATH, "w") as f: json.dump(class_names, f)

                    progress.progress(100, text="✅ Training complete!")
                    n_cls = len(class_names)
                    st.success(f"Trained on **{len(X)} images** | Classes: {', '.join(class_names)} | Theme: **{THEMES[theme_key]['name']}**")
                    st.info("🔄 Refresh the page to see the new animated background!")

                    m1,m2,m3,m4 = st.columns(4)
                    m1.metric("Classes", n_cls)
                    m2.metric("Images",  len(X))
                    m3.metric("Train Acc", f"{train_acc:.2%}")
                    if val_acc is not None: m4.metric("Val Acc", f"{val_acc:.2%}")

                except Exception as e:
                    st.error(f"Training failed: {e}")

    # ── CSV ───────────────────────────────────────────────────────────
    elif upload_type == "📊 CSV file":
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
            st.markdown(f"**Preview** — {df.shape[0]} rows × {df.shape[1]} cols")
            st.dataframe(df.head(8), use_container_width=True)

            c1, c2 = st.columns(2)
            with c1: target_col = st.selectbox("Target column", df.columns.tolist()[::-1])
            with c2: st.info(f"Auto-detected task: **{infer_task(df, target_col)}**")

            with st.expander("📊 Quick EDA"):
                st.write("**Dtypes:**", df.dtypes.astype(str).to_dict())
                st.write("**Nulls:**",  df.isnull().sum().to_dict())
                num = df.select_dtypes(include=np.number).columns.tolist()
                if num: st.dataframe(df[num].describe(), use_container_width=True)

            if st.button("🚀 Train Tabular Model"):
                with st.spinner("Training Random Forest…"):
                    try:
                        # Detect theme from column names + filename
                        all_keywords = list(df.columns) + [uploaded.name, target_col]
                        theme_key = detect_theme(all_keywords)
                        dtype_label = "employee" if theme_key == "employee" else "tabular"

                        meta = train_tabular_model(df, target_col)

                        # Save a game sample (50 rows with true labels)
                        sample = df.dropna().sample(min(50, len(df)), random_state=42)
                        game_rows = []
                        for _, row in sample.iterrows():
                            r = row.to_dict()
                            r["__true_label__"] = str(r.pop(target_col, ""))
                            game_rows.append(r)
                        with open(os.path.join(MODEL_DIR,"game_sample.json"),"w") as f:
                            json.dump(game_rows, f, default=str)

                        with open(DATASET_META,"w") as f:
                            json.dump({"type": dtype_label, "theme": theme_key,
                                       "target_col": target_col}, f)

                        st.success(f"Model trained! Theme detected: **{THEMES[theme_key]['name']}**")
                        st.info("🔄 Refresh to see the new animated background!")
                        m1,m2,m3,m4 = st.columns(4)
                        m1.metric("Samples",meta["n_samples"]); m2.metric("Features",meta["n_features"])
                        m3.metric("Task",meta["task"].capitalize()); m4.metric(meta["score_label"],meta["score_fmt"])
                        imp_df = (pd.DataFrame({"Feature":list(meta["importances"].keys()),
                                                "Importance":list(meta["importances"].values())})
                                  .sort_values("Importance",ascending=False).head(15))
                        st.markdown("**Feature Importances**")
                        st.bar_chart(imp_df.set_index("Feature"))
                    except Exception as e:
                        st.error(f"Training failed: {e}")

    # ── ZIP with CSV ──────────────────────────────────────────────────
    else:
        uploaded = st.file_uploader("Upload ZIP with CSV", type=["zip"])
        if uploaded:
            with st.spinner("Extracting…"):
                try:
                    extract_dir = extract_zip(uploaded)
                    dtype, files = detect_zip_contents(extract_dir)
                    if dtype != "tabular": st.error("No CSV found."); st.stop()
                except Exception as e:
                    st.error(f"ZIP error: {e}"); st.stop()
            names = [os.path.basename(f) for f in files]
            chosen = files[names.index(st.selectbox("Select CSV", names))]
            df = pd.read_csv(chosen)
            st.dataframe(df.head(8), use_container_width=True)
            c1, c2 = st.columns(2)
            with c1: target_col = st.selectbox("Target column", df.columns.tolist()[::-1])
            with c2: st.info(f"Auto-detected: **{infer_task(df, target_col)}**")
            if st.button("🚀 Train Tabular Model"):
                with st.spinner("Training…"):
                    try:
                        all_keywords = list(df.columns) + [uploaded.name, target_col]
                        theme_key = detect_theme(all_keywords)
                        meta = train_tabular_model(df, target_col)
                        sample = df.dropna().sample(min(50,len(df)), random_state=42)
                        game_rows = []
                        for _, row in sample.iterrows():
                            r = row.to_dict(); r["__true_label__"] = str(r.pop(target_col,""))
                            game_rows.append(r)
                        with open(os.path.join(MODEL_DIR,"game_sample.json"),"w") as f:
                            json.dump(game_rows, f, default=str)
                        with open(DATASET_META,"w") as f:
                            json.dump({"type":"employee" if theme_key=="employee" else "tabular",
                                       "theme":theme_key, "target_col":target_col}, f)
                        st.success(f"Trained! Theme: **{THEMES[theme_key]['name']}**")
                        st.info("🔄 Refresh for new background!")
                        m1,m2,m3,m4 = st.columns(4)
                        m1.metric("Samples",meta["n_samples"]); m2.metric("Features",meta["n_features"])
                        m3.metric("Task",meta["task"].capitalize()); m4.metric(meta["score_label"],meta["score_fmt"])
                    except Exception as e:
                        st.error(f"Training failed: {e}")


# ════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ════════════════════════════════════════════════════════════════════════

elif page == "🔮 Predict":
    st.markdown('<div class="section-header">🔮 Predict</div>', unsafe_allow_html=True)
    pred_type = st.radio("Prediction type",
                         ["🖼️ Image classification","📊 Tabular / numeric prediction"],
                         horizontal=True)

    if pred_type == "🖼️ Image classification":
        if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
            st.warning("No image model yet. Upload & train first."); st.stop()
        with open(LABELS_PATH) as f: class_names = json.load(f)
        st.markdown("**Trained classes:** " + " ".join(
            f'<span class="pill">{c}</span>' for c in class_names), unsafe_allow_html=True)
        uploaded_img = st.file_uploader("Upload an image", type=["jpg","jpeg","png","bmp","webp"])
        if uploaded_img:
            c_img, c_res = st.columns(2)
            with c_img:
                st.image(uploaded_img, caption="Input", use_container_width=True)
            with c_res:
                with st.spinner("Running inference…"):
                    try:
                        img_bytes = uploaded_img.read()
                        label, conf = predict_image(img_bytes)
                        st.markdown('<div class="result-box">', unsafe_allow_html=True)
                        st.markdown(f"### 🏷️ {label.upper()}")
                        st.markdown(f"**Confidence:** {conf:.2%}")
                        st.progress(float(conf))
                        if conf < 0.6: st.warning("Low confidence — try a clearer image.")
                        st.markdown('</div>', unsafe_allow_html=True)
                        import pickle
                        with open(MODEL_PATH,"rb") as f: bndl = pickle.load(f)
                        img_arr = np.array(
                            Image.open(io.BytesIO(img_bytes)).convert("RGB").resize(IMG_SIZE),
                            dtype=np.float32) / 255.0
                        feat  = bndl["scaler"].transform([img_to_features(img_arr)])
                        proba = bndl["model"].predict_proba(feat)[0].tolist()
                        st.bar_chart(pd.DataFrame({"Probability %":[round(p*100,1) for p in proba]},
                                                  index=class_names))
                    except Exception as e:
                        st.error(f"Prediction error: {e}")
    else:
        if not (os.path.exists(TAB_MODEL_PATH) and os.path.exists(TAB_META_PATH)):
            st.warning("No tabular model yet. Upload & train first."); st.stop()
        with open(TAB_META_PATH) as f: meta = json.load(f)
        import pickle
        with open(TAB_MODEL_PATH,"rb") as f: bundle = pickle.load(f)
        feature_cols = meta["feature_cols"]
        st.markdown(f"**Target:** `{meta['target_col']}` | **Task:** {meta['task'].capitalize()} | **{meta['score_label']}:** {meta['score_fmt']}")

        tab1, tab2 = st.tabs(["✏️ Fill form","📋 Paste CSV row"])
        with tab1:
            input_dict = {}
            cols = st.columns(3)
            for i, col in enumerate(feature_cols):
                with cols[i%3]:
                    if col in bundle["encoders"]:
                        input_dict[col] = st.selectbox(col, list(bundle["encoders"][col].classes_), key=f"f_{col}")
                    else:
                        input_dict[col] = st.number_input(col, value=0.0, key=f"f_{col}")
            if st.button("🔮 Predict", key="fp"):
                try:
                    result = predict_tabular(input_dict)
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    if result["task"] == "classification":
                        st.markdown(f"### 🏷️ {result['label']}")
                        st.markdown(f"**Confidence:** {result['confidence']:.2%}")
                        st.progress(float(result["confidence"]))
                    else:
                        st.markdown(f"### 📈 Predicted Value")
                        st.metric("Result", result["value"])
                    st.markdown('</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error: {e}")
        with tab2:
            sample = f"{','.join(feature_cols)}\n{','.join(['0']*len(feature_cols))}"
            csv_text = st.text_area("CSV row", value=sample, height=100)
            if st.button("🔮 Predict from CSV", key="cp"):
                try:
                    row_df = pd.read_csv(io.StringIO(csv_text))
                    result = predict_tabular(row_df.iloc[0].to_dict())
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    if result["task"] == "classification":
                        st.markdown(f"### 🏷️ {result['label']}")
                        st.markdown(f"**Confidence:** {result['confidence']:.2%}")
                        st.progress(float(result["confidence"]))
                    else:
                        st.markdown(f"### 📈 Result: **{result['value']}**")
                    st.markdown('</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error: {e}")


# ════════════════════════════════════════════════════════════════════════
# PAGE: GAMES
# ════════════════════════════════════════════════════════════════════════

elif page == "🎮 Image Quiz Game":
    st.markdown('<div class="section-header">🎮 Image Quiz Game</div>', unsafe_allow_html=True)
    st.markdown("Test your eyes against the ML model! Can you beat it?")
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH) as f: class_names = json.load(f)
        show_image_quiz(class_names)
    else:
        st.warning("Upload an image dataset first to unlock this game.")

elif page == "🎮 Attrition Challenge":
    st.markdown('<div class="section-header">🎮 Attrition Predictor Challenge</div>', unsafe_allow_html=True)
    st.markdown("Study each employee's profile and predict if they'll leave. Then see if the ML model agrees!")
    show_attrition_game()

