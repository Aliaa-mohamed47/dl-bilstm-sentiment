import html as _html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import clean_text_paper, clean_text_improved, clean_text_arabic, preprocess_text
from src.dataset_loader import encode
from src.bilstm_model import build_model as build_paper_model

try:
    from src.improved_model import build_model as build_improved_model
except Exception:
    build_improved_model = build_paper_model

# --------------------------------------------------------------------------- #
# Paths & Constants
# --------------------------------------------------------------------------- #
MODELS_DIR = ROOT / "models"
CACHE_DIR = MODELS_DIR / "cache"
FIG_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
CFG_PATH = ROOT / "configs" / "new_dataset.yaml"

# Locked preprocessing mode per trained model family (matches configs/new_dataset.yaml)
CKPT_MODE = {
    "bilstm": "paper",
    "improved": "paper",
}

IMG_EXTS = {".png", ".jpg", ".jpeg"}
ARABIC_NEG_WORDS = {
    "لا", "لم", "لن", "ليس", "ليست", "ليسوا", "مش", "ما", "غير", "بدون", "بلا",
    "لكن", "ولكن", "بس", "الا", "ضد"
}
NEG_WORDS = {"not", "no", "never", "neither", "nor", "against", "but", "however"} | ARABIC_NEG_WORDS

EXAMPLES = {
    "Strong Positive": "The pork shoulder and shrimp ceviche were outstanding! Friendly staff, fast service, and great atmosphere. Definitely coming back.",
    "Strong Negative": "Terrible hostess experience. The food arrived cold after waiting 45 minutes and the manager was completely rude. Never again.",
    "Negation ('no complaints')": "We visited three times this month. Service takes a little long, but the food is delicious and we have no complaints at all.",
    "Arabic Positive": "المكان تحفة والخدمة سريعة جداً والأكل طعمه ممتاز، أكيد هرجع تاني.",
    "Arabic Negation": "الخدمة مش وحشة بس الأكل وصل بارد والتعامل مكانش أحسن حاجة.",
}

# Palette (kept in one place so charts match the CSS)
C_TEXT = "#eef1f7"
C_MUTED = "#a3adc2"
C_POS = "#34d399"
C_NEG = "#fb7185"
C_GOLD = "#f5b84b"

# --------------------------------------------------------------------------- #
# Page Config & Theme
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="SentimAI | Neural Sentiment Studio",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg: #0a0d14;
    --surface: #111726;
    --surface-2: #172036;
    --line: #25304a;
    --text: #eef1f7;
    --muted: #a3adc2;
    --gold: #f5b84b;
    --pos: #34d399;
    --neg: #fb7185;
}

/* ---------- Chrome cleanup ---------- */
[data-testid="stStatusWidget"], [data-testid="stDecoration"], .stDeployButton, #MainMenu, footer {
    display: none !important;
}
header[data-testid="stHeader"] { background: transparent !important; }

/* ---------- Canvas: ink + faint measurement grid ---------- */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text);
}
.stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    background-image:
        radial-gradient(ellipse 70% 40% at 50% -5%, rgba(245,184,75,0.10), transparent 70%),
        linear-gradient(rgba(148,163,184,0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148,163,184,0.045) 1px, transparent 1px);
    background-size: 100% 100%, 44px 44px, 44px 44px;
    background-attachment: fixed;
}
.block-container { padding-top: 1.4rem !important; padding-bottom: 3rem !important; max-width: 1400px !important; }

/* ---------- Global text contrast ---------- */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label { color: var(--text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
h1, h2, h3, h4, h5 { color: var(--text) !important; font-family: 'Sora', sans-serif !important; letter-spacing: -0.02em; }
hr { border-color: var(--line) !important; }

/* ---------- Hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, #121a2e 0%, #0e1424 100%);
    border: 1px solid var(--line);
    border-radius: 22px;
    padding: 2rem 2.4rem 1.7rem 2.4rem;
    margin-bottom: 1.2rem;
}
.hero::after {
    content: "";
    position: absolute; right: -80px; top: -80px;
    width: 320px; height: 320px; border-radius: 50%;
    background: radial-gradient(circle, rgba(245,184,75,0.16), transparent 65%);
}
.hero-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 0.9rem; }
.tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--gold); border: 1px solid rgba(245,184,75,0.45); background: rgba(245,184,75,0.08);
    padding: 4px 11px; border-radius: 999px;
}
.tag-soft { color: var(--muted); border-color: var(--line); background: transparent; }
.hero h1 {
    margin: 0; font-size: 2.3rem; line-height: 1.15; font-weight: 800;
    color: var(--text) !important;
}
.hero h1 em { font-style: normal; color: var(--gold); }
.hero p { margin: 0.8rem 0 0 0; color: var(--muted); font-size: 0.98rem; max-width: 820px; line-height: 1.6; }
.hero-spectrum {
    margin-top: 1.3rem; height: 5px; border-radius: 99px;
    background: linear-gradient(90deg, var(--neg) 0%, #fbbf24 50%, var(--pos) 100%);
    opacity: 0.9;
}

/* ---------- KPI cards ---------- */
.kpi {
    position: relative; overflow: hidden;
    background: var(--surface); border: 1px solid var(--line); border-radius: 16px;
    padding: 1.1rem 1.25rem 1.05rem 1.25rem; height: 100%;
    transition: transform .18s ease, border-color .18s ease;
}
.kpi:hover { transform: translateY(-2px); border-color: rgba(245,184,75,0.55); }
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--accent, var(--gold)); }
.kpi-tag { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase; color: var(--muted); }
.kpi-num { font-family: 'Sora', sans-serif; font-size: 1.35rem; font-weight: 700; color: var(--text); margin: 0.3rem 0 0.15rem 0; }
.kpi-desc { font-size: 0.78rem; color: var(--muted); }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; background: var(--accent, var(--gold)); box-shadow: 0 0 8px var(--accent, var(--gold)); }

/* ---------- Section headers ---------- */
.sec { margin: 0.2rem 0 0.7rem 0; }
.sec-title { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.05rem; color: var(--text); }
.sec-sub { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
.sec-title::before { content: "◆"; color: var(--gold); font-size: 0.7rem; margin-right: 9px; vertical-align: middle; }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px; background: var(--surface); padding: 6px; border-radius: 14px; border: 1px solid var(--line);
}
.stTabs [data-baseweb="tab"] {
    height: 42px; border-radius: 10px; padding: 0 20px; background: transparent !important;
}
.stTabs [data-baseweb="tab"] p { color: var(--muted) !important; font-weight: 600; font-size: 0.9rem; }
.stTabs [data-baseweb="tab"]:hover p { color: var(--text) !important; }
.stTabs [aria-selected="true"] { background: var(--gold) !important; }
.stTabs [aria-selected="true"] p { color: #1a1204 !important; font-weight: 700; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ---------- Inputs ---------- */
.stTextArea textarea, .stTextInput input {
    background-color: var(--surface) !important; color: var(--text) !important;
    border: 1px solid var(--line) !important; border-radius: 14px !important;
    font-size: 1rem !important; line-height: 1.6 !important;
}
.stTextArea textarea::placeholder, .stTextInput input::placeholder { color: var(--muted) !important; }
.stTextArea textarea:focus, .stTextInput input:focus { border-color: var(--gold) !important; box-shadow: 0 0 0 2px rgba(245,184,75,0.22) !important; }

[data-baseweb="select"] > div { background-color: var(--surface-2) !important; border: 1px solid var(--line) !important; border-radius: 10px !important; }
[data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] svg { color: var(--text) !important; fill: var(--text) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"], [data-baseweb="popover"] > div { background-color: var(--surface-2) !important; }
[data-baseweb="popover"] li { color: var(--text) !important; background-color: transparent !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background-color: rgba(245,184,75,0.16) !important; }

[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: var(--text) !important; }
.stSlider [role="slider"] { background-color: var(--gold) !important; box-shadow: 0 0 0 4px rgba(245,184,75,0.25) !important; }

.stButton > button {
    background: var(--surface-2) !important; border: 1px solid var(--line) !important; border-radius: 10px !important;
    transition: all .16s ease !important;
}
.stButton > button p { color: var(--text) !important; font-weight: 600 !important; font-size: 0.82rem !important; }
.stButton > button:hover { border-color: var(--gold) !important; background: rgba(245,184,75,0.10) !important; }
.stButton > button:hover p { color: var(--gold) !important; }

/* ---------- Expander / containers / alerts / code ---------- */
[data-testid="stExpander"] { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 16px !important; }
[data-testid="stExpander"] details,
[data-testid="stExpander"] details[open] { background: var(--surface) !important; border: none !important; }
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stExpander"] summary:active,
[data-testid="stExpander"] details[open] > summary {
    background: var(--surface-2) !important;
    background-color: var(--surface-2) !important;
    color: var(--text) !important;
    outline: none !important;
    box-shadow: none !important;
}
[data-testid="stExpander"] summary:hover {
    background: #1d2945 !important;
    background-color: #1d2945 !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary:hover p,
[data-testid="stExpander"] summary:hover span { color: var(--text) !important; font-weight: 600; }
[data-testid="stExpander"] summary svg,
[data-testid="stExpander"] summary:hover svg { fill: var(--gold) !important; color: var(--gold) !important; }
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 16px !important; }
[data-testid="stAlert"] { background: var(--surface-2) !important; border: 1px solid var(--line) !important; border-radius: 12px !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: var(--text) !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code, code { background: #0d1320 !important; color: var(--gold) !important; font-family: 'JetBrains Mono', monospace !important; }
[data-testid="stProgress"] p { color: var(--text) !important; }

/* ---------- Verdict ---------- */
.verdict {
    border-radius: 18px; padding: 1.2rem 1.4rem 1.3rem 1.4rem; border: 1px solid var(--line);
    background: linear-gradient(145deg, var(--surface-2) 0%, var(--surface) 100%);
    position: relative; overflow: hidden;
}
.verdict.pos { border-color: rgba(52,211,153,0.55); box-shadow: 0 0 0 1px rgba(52,211,153,0.08), 0 14px 34px -14px rgba(52,211,153,0.35); }
.verdict.neg { border-color: rgba(251,113,133,0.55); box-shadow: 0 0 0 1px rgba(251,113,133,0.08), 0 14px 34px -14px rgba(251,113,133,0.35); }
.v-label { font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.v-row { display: flex; align-items: flex-end; justify-content: space-between; gap: 12px; margin-top: 0.3rem; }
.v-word { font-family: 'Sora', sans-serif; font-size: 2rem; font-weight: 800; line-height: 1; }
.verdict.pos .v-word { color: var(--pos); }
.verdict.neg .v-word { color: var(--neg); }
.v-conf { text-align: right; }
.v-conf b { font-family: 'Sora', sans-serif; font-size: 1.7rem; color: var(--text); }
.v-conf span { display: block; font-size: 0.7rem; color: var(--muted); letter-spacing: 0.08em; text-transform: uppercase; }
.v-meta { margin-top: 0.7rem; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: var(--muted); }

/* Spectrum meter (signature element) */
.spectrum { margin-top: 1.5rem; padding: 0 4px; }
.spec-ends { display: flex; justify-content: space-between; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; margin-bottom: 8px; }
.spec-ends .n { color: var(--neg); } .spec-ends .p { color: var(--pos); }
.spec-track {
    position: relative; height: 12px; border-radius: 99px;
    background: linear-gradient(90deg, var(--neg) 0%, #fbbf24 50%, var(--pos) 100%);
}
.spec-track::after { content: ""; position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: rgba(238,241,247,0.45); }
.spec-marker {
    position: absolute; top: 50%; width: 24px; height: 24px; border-radius: 50%;
    transform: translate(-50%, -50%); background: var(--bg); border: 4px solid var(--text);
    box-shadow: 0 0 0 4px rgba(238,241,247,0.14), 0 6px 18px rgba(0,0,0,0.6);
    transition: left .5s cubic-bezier(.2,.8,.2,1); z-index: 2;
}
.spec-scale { display: flex; justify-content: space-between; margin-top: 10px; font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: var(--muted); }

.verdict.warn { border-color: rgba(245,184,75,0.6); box-shadow: 0 14px 34px -14px rgba(245,184,75,0.3); }
.verdict.warn .v-word { color: var(--gold); font-size: 1.7rem; }
.lowconf { margin-top: 0.8rem; font-size: 0.8rem; color: #ffd98a; background: rgba(245,184,75,0.10); border: 1px solid rgba(245,184,75,0.4); padding: 6px 10px; border-radius: 8px; }

/* ---------- Tokens ---------- */
.tokwrap { line-height: 2.5; }
.tok, .chip {
    display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; color: var(--text);
    padding: 3px 10px; border-radius: 8px; margin: 2px 4px 2px 0; border: 1px solid var(--line); background: var(--surface-2);
}
.tok-neg, .chip-neg { color: #ffd98a; border-color: rgba(245,184,75,0.8) !important; font-weight: 600; box-shadow: inset 0 -2px 0 rgba(245,184,75,0.9); }
.legend { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 0.7rem; font-size: 0.74rem; color: var(--muted); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }

/* ---------- Tables (HTML so text is always readable) ---------- */
.tbl-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; background: var(--surface); }
table.tbl { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
table.tbl th {
    text-align: left; padding: 11px 14px; background: var(--surface-2); color: var(--gold);
    font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 700; border-bottom: 1px solid var(--line); white-space: nowrap;
}
table.tbl td { padding: 10px 14px; color: var(--text); border-bottom: 1px solid rgba(37,48,74,0.7); font-family: 'Inter', sans-serif; }
table.tbl tr:last-child td { border-bottom: none; }
table.tbl tr:hover td { background: rgba(245,184,75,0.05); }

/* ---------- Architecture flow ---------- */
.flow { position: relative; padding-left: 6px; }
.stage { display: flex; gap: 14px; align-items: stretch; margin-bottom: 4px; }
.stage-rail { display: flex; flex-direction: column; align-items: center; width: 30px; }
.stage-n {
    width: 28px; height: 28px; border-radius: 50%; background: var(--gold); color: #1a1204;
    font-family: 'Sora', sans-serif; font-weight: 800; font-size: 0.8rem; display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.stage-line { flex: 1; width: 2px; background: linear-gradient(var(--gold), rgba(245,184,75,0.12)); margin: 3px 0; }
.stage-card { flex: 1; background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 0.75rem 1rem; margin-bottom: 10px; }
.stage-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
.stage-name { font-family: 'Sora', sans-serif; font-weight: 600; font-size: 0.95rem; color: var(--text); }
.shape { font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: var(--gold); background: rgba(245,184,75,0.1); border: 1px solid rgba(245,184,75,0.35); padding: 2px 9px; border-radius: 7px; }
.stage-spec { font-size: 0.82rem; color: var(--muted); margin-top: 4px; }

.opt { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 0.9rem 1.1rem; margin-top: 0.9rem; }
.opt div { font-size: 0.86rem; color: var(--muted); padding: 3px 0; }
.opt b { color: var(--text); }
.opt code { font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# HTML helpers
# --------------------------------------------------------------------------- #
def compact(s: str) -> str:
    """Strip indentation so Markdown never treats the HTML as a code block."""
    return "".join(line.strip() for line in s.strip().splitlines())


def section(title: str, sub: str = ""):
    sub_html = f'<div class="sec-sub">{_html.escape(sub)}</div>' if sub else ""
    st.markdown(compact(f'<div class="sec"><div class="sec-title">{_html.escape(title)}</div>{sub_html}</div>'),
                unsafe_allow_html=True)


def html_table(df: pd.DataFrame):
    head = "".join(f"<th>{_html.escape(str(c))}</th>" for c in df.columns)
    body = ""
    for _, row in df.iterrows():
        cells = ""
        for v in row.values:
            if isinstance(v, float):
                v = f"{v:.4f}".rstrip("0").rstrip(".") if not np.isnan(v) else "—"
            cells += f"<td>{_html.escape(str(v))}</td>"
        body += f"<tr>{cells}</tr>"
    st.markdown(compact(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'),
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Config, Model & Preview Loaders
# --------------------------------------------------------------------------- #
def load_yaml_cfg():
    if CFG_PATH.exists():
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {"model": {}, "embedding": {}, "data": {"max_len": 250}}


def get_ckpt_family(ckpt_path: Path) -> str:
    return "improved" if "improved" in ckpt_path.name.lower() else "bilstm"


def get_locked_mode(ckpt_path: Path) -> str:
    name = ckpt_path.name.lower()
    if "arabic" in name:
        return "arabic"
    if "negaware" in name:
        return "improved"
    return CKPT_MODE[get_ckpt_family(ckpt_path)]


def find_checkpoints():
    if not MODELS_DIR.exists():
        return []
    has_improved_seed42 = (MODELS_DIR / "improved_yelp_seed42.pt").exists()
    files = []
    for p in MODELS_DIR.rglob("*"):
        if (
            p.suffix in {".pt", ".pth"}
            and "cache" not in p.parts
            and "resume" not in p.parts
            and "baseline" not in p.name.lower()
            and ("yelp" in p.name.lower() or "arabic" in p.name.lower() or p.name.startswith("bilstm_") or p.name.startswith("improved_"))
        ):
            if "improved_yelp" in p.name.lower() and not has_improved_seed42:
                continue
            files.append(p)
    return sorted(files, key=lambda p: (p.name != "bilstm_yelp_seed42.pt", p.name))


def resolve_vocab_path(mode: str) -> Path:
    candidates = [
        CACHE_DIR / f"arabic_{mode}" / "vocab.json",
        CACHE_DIR / f"yelp_{mode}" / "vocab.json",
        CACHE_DIR / f"vocab_{mode}.json",
        CACHE_DIR / "vocab.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Vocabulary JSON not found in {CACHE_DIR} for mode='{mode}'.")


@st.cache_resource(show_spinner="Loading checkpoint...")
def load_real_model(ckpt_path: str, mode: str):
    vocab_file = resolve_vocab_path(mode)
    with open(vocab_file, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    emb_matrix = np.zeros((len(vocab), 300), dtype=np.float32)
    cfg = load_yaml_cfg()
    builder = build_improved_model if "improved" in Path(ckpt_path).name.lower() else build_paper_model
    model = builder(cfg, emb_matrix)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break
    model.load_state_dict(state)
    model.eval()
    return model, vocab


@st.cache_resource(show_spinner="Initializing baseline preview...")
def load_preview_model():
    if not TRAIN_CSV.exists():
        return None
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        df = pd.read_csv(TRAIN_CSV)
        texts = [preprocess_text(t, mode="paper") for t in df["text"].fillna("").astype(str)]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=80_000)
        X = vec.fit_transform(texts)
        clf = LogisticRegression(C=1.0, solver="liblinear", max_iter=500, random_state=42)
        clf.fit(X, df["label"].values)
        return vec, clf
    except Exception:
        return None


def predict_real(text: str, model, vocab: dict, mode: str, max_len: int) -> float:
    tokens = preprocess_text(text, mode=mode).split()
    x = encode([tokens], vocab, max_len)
    xt = torch.from_numpy(x).long()
    with torch.no_grad():
        logit = model(xt, (xt != 0).float())
        return float(torch.sigmoid(logit).item())


def predict_preview(text: str, preview, mode: str = "paper") -> float:
    cleaned = preprocess_text(text, mode=mode)
    if preview is None:
        pos = {"good", "great", "amazing", "excellent", "love", "loved", "perfect", "friendly", "delicious", "best", "outstanding"}
        neg = {"bad", "terrible", "awful", "rude", "cold", "worst", "horrible", "dirty", "slow", "not", "disappointing", "waste"}
        toks = cleaned.split()
        score = sum(t in pos for t in toks) - sum(t in neg for t in toks)
        return float(1.0 / (1.0 + np.exp(-score)))
    vec, clf = preview
    return float(clf.predict_proba(vec.transform([cleaned]))[0, 1])


def compute_word_contributions(text: str, base_prob: float, predict_fn, mode: str):
    tokens = preprocess_text(text, mode=mode).split()
    if len(tokens) < 2:
        return pd.DataFrame()
    unique_tokens = list(dict.fromkeys(tokens))[:12]
    rows = []
    for tok in unique_tokens:
        reduced = " ".join(t for t in tokens if t != tok)
        new_prob = predict_fn(reduced) if reduced.strip() else 0.5
        delta = (base_prob - new_prob) * 100.0
        rows.append({"Token": tok, "Impact": round(delta, 2)})
    return pd.DataFrame(rows).sort_values("Impact", ascending=True)


# --------------------------------------------------------------------------- #
# Visual components
# --------------------------------------------------------------------------- #
def detect_language(text: str) -> str:
    """Return 'en', 'ar', or 'unsupported'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    latin = sum(1 for c in letters if c.isascii())
    arabic = sum(1 for c in letters if "\u0600" <= c <= "\u06FF")
    if arabic / len(letters) >= 0.5:
        return "ar"
    if latin / len(letters) >= 0.5:
        return "en"
    return "unsupported"


def render_unsupported():
    st.markdown(compact("""
    <div class="verdict warn">
        <div class="v-label">Input not supported</div>
        <div class="v-word">ENGLISH OR ARABIC ONLY</div>
        <div class="v-meta">This studio supports English reviews (Yelp GloVe models) and Arabic reviews (Arabic FastText bonus model).
        Please enter a review in English or Arabic.</div>
    </div>
    """), unsafe_allow_html=True)


def render_verdict(prob: float, mode: str, title: str = "Model verdict"):
    is_pos = prob >= 0.5
    conf = (prob if is_pos else 1.0 - prob) * 100.0
    low_note = (
        '<div class="lowconf">Low confidence: the score is close to the 0.5 decision boundary, treat this as uncertain.</div>'
        if conf < 60.0 else ""
    )
    cls, word = ("pos", "POSITIVE") if is_pos else ("neg", "NEGATIVE")
    pos_pct = min(max(prob * 100.0, 2.0), 98.0)
    st.markdown(compact(f"""
    <div class="verdict {cls}">
        <div class="v-label">{_html.escape(title)}</div>
        <div class="v-row">
            <div class="v-word">{word}</div>
            <div class="v-conf"><b>{conf:.1f}%</b><span>confidence</span></div>
        </div>
        <div class="v-meta">P(Positive) = {prob:.4f} &nbsp;·&nbsp; margin {prob - 0.5:+.4f} &nbsp;·&nbsp; mode: {_html.escape(mode)}</div>
        {low_note}
        <div class="spectrum">
            <div class="spec-ends"><span class="n">NEGATIVE</span><span class="p">POSITIVE</span></div>
            <div class="spec-track"><div class="spec-marker" style="left:{pos_pct:.2f}%"></div></div>
            <div class="spec-scale"><span>0.0</span><span>0.5</span><span>1.0</span></div>
        </div>
    </div>
    """), unsafe_allow_html=True)


def render_token_heatmap(tokens, imp_df):
    impact = dict(zip(imp_df["Token"], imp_df["Impact"])) if not imp_df.empty else {}
    mx = max((abs(v) for v in impact.values()), default=0.0) or 1.0
    spans = []
    for t in tokens:
        v = impact.get(t)
        cls = "tok tok-neg" if t in NEG_WORDS else "tok"
        style, title = "", ""
        if v is not None:
            a = 0.14 + 0.55 * min(abs(v) / mx, 1.0)
            rgb = "52,211,153" if v >= 0 else "251,113,133"
            style = f' style="background:rgba({rgb},{a:.2f});border-color:rgba({rgb},0.85);"'
            title = f' title="{v:+.2f}%"'
        spans.append(f'<span class="{cls}"{style}{title}>{_html.escape(t)}</span>')
    st.markdown(compact(
        '<div class="tokwrap">' + "".join(spans) + "</div>"
        '<div class="legend">'
        '<span><i style="background:rgba(52,211,153,0.6)"></i>pushes toward positive</span>'
        '<span><i style="background:rgba(251,113,133,0.6)"></i>pushes toward negative</span>'
        '<span><i style="background:transparent;border:2px solid #f5b84b"></i>negation / contrast cue</span>'
        '</div>'
    ), unsafe_allow_html=True)


def list_figures():
    if not FIG_DIR.exists():
        return [], []
    imgs = sorted(p for p in FIG_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
    improved = [p for p in imgs if "improved" in p.name.lower()]
    main_imgs = [p for p in imgs if "improved" not in p.name.lower()]
    return main_imgs, improved


def render_image_grid(paths, cols=2):
    for i in range(0, len(paths), cols):
        columns = st.columns(cols)
        for col, path in zip(columns, paths[i:i + cols]):
            with col:
                with st.container(border=True):
                    st.image(str(path), width="stretch")
                    st.caption(f"Figure: `{path.name}`")


# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(compact("""
<div class="hero">
    <div class="hero-top">
        <span class="tag">IEEE Access 2020</span>
        <span class="tag tag-soft">Hameed &amp; Garcia-Zapirain</span>
        <span class="tag tag-soft">PyTorch · Yelp Polarity &amp; Arabic HARD</span>
    </div>
    <h1>Sentim<em>AI</em> — Bilingual Neural Sentiment Studio</h1>
    <p>Single-layer BiLSTM reproduction on Yelp Polarity, extended with a 2-layer BiLSTM + Additive Attention model, negation-aware preprocessing, and cross-lingual Arabic generalization.</p>
    <div class="hero-spectrum"></div>
</div>
"""), unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Control panel
# --------------------------------------------------------------------------- #
yaml_cfg = load_yaml_cfg()
default_max_len = int(yaml_cfg.get("data", {}).get("max_len", 250))
checkpoints = find_checkpoints()
model = vocab = None
load_error = None
chosen = None

with st.expander("Model & Hyperparameter Controls", expanded=True):
    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.3, 1.5], gap="large")
    with ctrl3:
        if checkpoints:
            chosen = st.selectbox("Active Checkpoint (.pt)", checkpoints, format_func=lambda p: p.name)
            locked_mode = get_locked_mode(chosen)
        else:
            st.selectbox("Active Checkpoint (.pt)", ["Baseline Preview (TF-IDF + LogReg)"], disabled=True)
            locked_mode = "paper"

    with ctrl1:
        clean_mode = st.selectbox(
            "Preprocessing Pipeline",
            ["paper", "improved", "arabic"],
            index=["paper", "improved", "arabic"].index(locked_mode),
            disabled=(chosen is not None),
            help="Locked to CKPT_MODE when a trained checkpoint is loaded so vocabulary indices always match.",
        )
    with ctrl2:
        max_len = st.slider(
            "Sequence Length (max_len)",
            min_value=40,
            max_value=400,
            value=150 if locked_mode == "arabic" else default_max_len,
            step=10,
            help=f"Trained default from config: {default_max_len} (150 for Arabic)",
        )

if chosen is not None:
    try:
        model, vocab = load_real_model(str(chosen), clean_mode)
    except Exception as e:
        load_error = str(e)

if load_error:
    st.error(f"Checkpoint load error: {load_error}")

preview_mode = model is None
preview = load_preview_model() if preview_mode else None
active_family = get_ckpt_family(chosen) if (not preview_mode and chosen is not None) else "bilstm"

# --------------------------------------------------------------------------- #
# KPI cards (computed directly from loaded model)
# --------------------------------------------------------------------------- #
if not preview_mode and model is not None:
    backbone_name = "2-layer BiLSTM + Attention" if active_family == "improved" else "BiLSTM-16"
    backbone_desc = (
        "FastText cc.ar.300 + Attention"
        if clean_mode == "arabic"
        else ("GloVe 840B 300d + Additive Attention" if active_family == "improved" else "GloVe 840B 300d + dual pooling")
    )
    non_emb_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("embedding"))
    params_display = f"{non_emb_params:,}"
else:
    backbone_name = "TF-IDF + LogReg"
    backbone_desc = "Fallback preview (no .pt loaded)"
    params_display = "N/A"

st.write("")
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(compact('<div class="kpi" style="--accent:#38bdf8"><div class="kpi-tag">Benchmark Datasets</div><div class="kpi-num">60K EN / 38K AR</div><div class="kpi-desc">Balanced Yelp Polarity &amp; Arabic HARD</div></div>'), unsafe_allow_html=True)
with k2:
    st.markdown(compact(f'<div class="kpi" style="--accent:#a78bfa"><div class="kpi-tag">Neural Backbone</div><div class="kpi-num">{_html.escape(backbone_name)}</div><div class="kpi-desc">{_html.escape(backbone_desc)}</div></div>'), unsafe_allow_html=True)
with k3:
    st.markdown(compact(f'<div class="kpi" style="--accent:#34d399"><div class="kpi-tag">Trainable Params</div><div class="kpi-num">{_html.escape(params_display)}</div><div class="kpi-desc">Excluding embedding table</div></div>'), unsafe_allow_html=True)
with k4:
    eng_title = f"{backbone_name} Active" if not preview_mode else "Baseline Preview"
    eng_sub = chosen.name if (not preview_mode and chosen) else "Awaiting models/*.pt"
    eng_color = "#34d399" if not preview_mode else "#f5b84b"
    st.markdown(compact(f'<div class="kpi" style="--accent:{eng_color}"><div class="kpi-tag">Inference Engine</div><div class="kpi-num"><span class="dot"></span>{_html.escape(eng_title)}</div><div class="kpi-desc">{_html.escape(eng_sub)}</div></div>'), unsafe_allow_html=True)

st.write("")

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
tab1, tab2, tab3, tab4 = st.tabs([
    "Live Sentiment Studio",
    "Evaluation & Benchmarks",
    "Enhanced Model & Bonus",
    "Architecture & Data Audit",
])

# ================= TAB 1: LIVE STUDIO ================= #
with tab1:
    if "review_text" not in st.session_state:
        st.session_state.review_text = EXAMPLES["Negation ('no complaints')"]

    ex_cols = st.columns(len(EXAMPLES))
    for col, (label_btn, ex_text) in zip(ex_cols, EXAMPLES.items()):
        if col.button(label_btn, width="stretch"):
            st.session_state.review_text = ex_text

    review_input = st.text_input(
        "Review Input",
        key="review_text",
        placeholder="Type an English or Arabic review and press Enter...",
        label_visibility="collapsed",
    )

    lang = detect_language(review_input) if review_input.strip() else "en"

    if review_input.strip() and lang == "unsupported":
        st.write("")
        render_unsupported()
    elif review_input.strip() and lang == "ar":
        ar_ckpt = MODELS_DIR / "improved_arabic_seed42.pt"
        ar_cleaned = clean_text_arabic(review_input)
        st.write("")
        if ar_ckpt.exists():
            try:
                ar_mod, ar_voc = load_real_model(str(ar_ckpt), "arabic")
                ar_prob = predict_real(review_input, ar_mod, ar_voc, "arabic", 150)
                ar_pred_fn = lambda t: predict_real(t, ar_mod, ar_voc, "arabic", 150)
                ar_imp_df = compute_word_contributions(review_input, ar_prob, ar_pred_fn, "arabic")

                col_l, col_r = st.columns([1.05, 1.35], gap="large")
                with col_l:
                    section("Arabic Classification Verdict", f"Active checkpoint: {ar_ckpt.name}")
                    render_verdict(ar_prob, "arabic", title="Arabic 2L BiLSTM + Attention")
                with col_r:
                    section("Arabic Attribution Heatmap", "Tokens shaded by prediction impact (Negation-Aware Arabic)")
                    with st.container(border=True):
                        ar_tokens = ar_cleaned.split()
                        if ar_tokens:
                            render_token_heatmap(ar_tokens, ar_imp_df)
                        else:
                            st.code("(empty -> mapped to <UNK>)")
            except Exception as e:
                st.error(f"Arabic model error: {e}")
        else:
            st.warning("Arabic bonus model (`models/improved_arabic_seed42.pt`) is not found yet.")
    elif review_input.strip():
        active_en_mode = "paper" if clean_mode == "arabic" else clean_mode
        active_en_model, active_en_vocab = model, vocab
        if clean_mode == "arabic" and (MODELS_DIR / "improved_yelp_seed42_negaware.pt").exists():
            active_en_model, active_en_vocab = load_real_model(
                str(MODELS_DIR / "improved_yelp_seed42_negaware.pt"), "improved"
            )
            active_en_mode = "improved"

        paper_cleaned = clean_text_paper(review_input)
        imp_cleaned = clean_text_improved(review_input)

        if preview_mode or active_en_model is None:
            prob = predict_preview(review_input, preview, active_en_mode)
            pred_fn = lambda t: predict_preview(t, preview, active_en_mode)
        else:
            prob = predict_real(review_input, active_en_model, active_en_vocab, active_en_mode, int(max_len))
            pred_fn = lambda t: predict_real(t, active_en_model, active_en_vocab, active_en_mode, int(max_len))

        imp_df = compute_word_contributions(review_input, prob, pred_fn, active_en_mode)

        paper_ckpt = MODELS_DIR / "bilstm_yelp_seed42.pt"
        imp_ckpt = MODELS_DIR / "improved_yelp_seed42.pt"
        neg_ckpt = MODELS_DIR / "improved_yelp_seed42_negaware.pt"
        if not preview_mode and paper_ckpt.exists() and imp_ckpt.exists():
            try:
                p_mod, p_voc = load_real_model(str(paper_ckpt), "paper")
                i_mod, i_voc = load_real_model(str(imp_ckpt), "paper")
                p_prob = predict_real(review_input, p_mod, p_voc, "paper", int(max_len))
                i_prob = predict_real(review_input, i_mod, i_voc, "paper", int(max_len))
                st.write("")
                if neg_ckpt.exists():
                    n_mod, n_voc = load_real_model(str(neg_ckpt), "improved")
                    n_prob = predict_real(review_input, n_mod, n_voc, "improved", int(max_len))
                    section("Side-by-Side Comparison on Yelp (Seed 42)", "Paper BiLSTM-16 vs. Enhanced vs. Enhanced + Negation-Aware")
                    c1, c2, c3 = st.columns(3, gap="medium")
                    with c1:
                        render_verdict(p_prob, "paper", title="1 · Paper BiLSTM-16")
                    with c2:
                        render_verdict(i_prob, "paper", title="2 · 2L BiLSTM + Attn")
                    with c3:
                        render_verdict(n_prob, "improved", title="3 · + Negation-Aware")
                else:
                    section("Side-by-Side Comparison on Yelp (Seed 42)", "Paper BiLSTM-16 vs. 2-layer BiLSTM + Attention")
                    cmp_l, cmp_r = st.columns(2, gap="large")
                    with cmp_l:
                        render_verdict(p_prob, "paper", title="Paper BiLSTM-16")
                    with cmp_r:
                        render_verdict(i_prob, "paper", title="2-layer BiLSTM + Attention")
            except Exception:
                pass

        st.write("")
        col_left, col_right = st.columns([1.05, 1.35], gap="large")

        with col_left:
            active_label = (
                "improved_yelp_seed42_negaware.pt (auto-switched for English)"
                if clean_mode == "arabic"
                else (chosen.name if chosen else "Preview")
            )
            section("Classification Verdict", f"Active checkpoint: {active_label}")
            render_verdict(prob, active_en_mode)

            st.write("")
            section("Token-Level Attribution", "Change in P(Positive) when the token is removed")
            if not imp_df.empty:
                if HAS_PLOTLY:
                    colors = [C_POS if v >= 0 else C_NEG for v in imp_df["Impact"]]
                    fig = go.Figure(go.Bar(
                        x=imp_df["Impact"],
                        y=imp_df["Token"],
                        orientation="h",
                        marker_color=colors,
                        text=[f"{v:+.2f}%" for v in imp_df["Impact"]],
                        textposition="outside",
                        textfont=dict(color=C_TEXT, size=11),
                        cliponaxis=False,
                    ))
                    fig.update_layout(
                        height=290,
                        margin=dict(l=10, r=55, t=5, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color=C_TEXT),
                        xaxis=dict(
                            title="Sentiment shift (%)",
                            title_font=dict(color=C_MUTED, size=11),
                            tickfont=dict(color=C_MUTED),
                            zeroline=True,
                            zerolinecolor="#3a4868",
                            gridcolor="rgba(148,163,184,0.10)",
                        ),
                        yaxis=dict(title="", tickfont=dict(color=C_TEXT, family="JetBrains Mono")),
                    )
                    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                else:
                    st.bar_chart(imp_df.set_index("Token")["Impact"], height=230)
            else:
                st.caption("Not enough tokens for attribution.")

        with col_right:
            section("Attribution Heatmap", f"Active pipeline ({active_en_mode}) tokens shaded by prediction impact")
            with st.container(border=True):
                active_tokens = (paper_cleaned if active_en_mode == "paper" else imp_cleaned).split()
                if active_tokens:
                    render_token_heatmap(active_tokens, imp_df)
                else:
                    st.code("(empty -> mapped to <UNK>)")

            st.write("")
            section("Preprocessing Pipeline Comparison")
            with st.container(border=True):
                st.markdown("**1 · Original paper pipeline** `clean_text_paper`")
                st.caption("Strips punctuation and all NLTK stopwords, which drops negation cues like 'no' and 'not':")
                p_tokens = paper_cleaned.split()
                if p_tokens:
                    pills = "".join(f'<span class="chip">{_html.escape(t)}</span>' for t in p_tokens)
                    st.markdown(pills, unsafe_allow_html=True)
                else:
                    st.code("(empty -> mapped to <UNK>)")
                st.caption(f"Retained tokens: **{len(p_tokens)}** / `{max_len}`")

            st.write("")
            with st.container(border=True):
                st.markdown("**2 · Negation-aware pipeline** `clean_text_improved`")
                st.caption("Expands contractions and keeps negation / contrast tokens (underlined in gold):")
                i_tokens = imp_cleaned.split()
                if i_tokens:
                    pills_imp = "".join(
                        f'<span class="{"chip chip-neg" if t in NEG_WORDS else "chip"}">{_html.escape(t)}</span>'
                        for t in i_tokens
                    )
                    st.markdown(pills_imp, unsafe_allow_html=True)
                else:
                    st.code("(empty -> mapped to <UNK>)")
                st.caption(f"Retained tokens: **{len(i_tokens)}** / `{max_len}`")
                st.info("Note: Each trained checkpoint strictly enforces the preprocessing pipeline specified in its YAML configuration.")

        st.info("Enter a review above or click one of the preset buttons to inspect predictions.")

# ================= TAB 2: BENCHMARKS ================= #
with tab2:
    section("Quantitative Results", "Mean ± Std across seeds 42, 123, 2024 (Yelp) & seed 42 (Arabic)")
    summary_path = METRICS_DIR / "summary_results.csv"
    if summary_path.exists():
        html_table(pd.read_csv(summary_path))
    else:
        st.warning("`results/metrics/summary_results.csv` not found yet.")

    st.write("")
    c_tune, c_hist = st.columns(2, gap="large")
    with c_tune:
        section("Baseline Validation Grid Search")
        tuning_path = METRICS_DIR / "baseline_yelp_tuning.csv"
        if tuning_path.exists():
            html_table(pd.read_csv(tuning_path))
        else:
            st.info("No baseline tuning file found.")

    with c_hist:
        section("Training Curves (Accuracy & Loss)")
        hist_files = sorted(METRICS_DIR.glob("*_history.csv")) if METRICS_DIR.exists() else []
        if hist_files:
            sel_hist = st.selectbox("Select training run", hist_files, format_func=lambda p: p.name)
            hdf = pd.read_csv(sel_hist).set_index("epoch")
            st.caption("Accuracy (`train_acc`, `val_acc`)")
            st.line_chart(hdf[["train_acc", "val_acc"]], height=180)
            st.caption("Loss (`train_loss`, `val_loss`)")
            st.line_chart(hdf[["train_loss", "val_loss"]], height=180)
        else:
            st.info("Awaiting `*_history.csv` from training runs.")

    st.divider()
    section("Paper Reproduction Evaluation Figures")
    main_imgs, _ = list_figures()
    if main_imgs:
        render_image_grid(main_imgs, cols=2)
    else:
        st.info("No figures found in `results/figures/` yet.")

# ================= TAB 3: ENHANCED MODEL & BONUS ================= #
with tab3:
    section("Complete Benchmark Summary Table", "All evaluated models across Yelp Polarity (3 seeds) & Arabic Reviews (seed 42)")
    summary_path = METRICS_DIR / "summary_results.csv"
    if summary_path.exists():
        html_table(pd.read_csv(summary_path))

    st.divider()
    section("Model Comparisons & Cross-Lingual Results", "Yelp Ablation Study, Paper Benchmarks & English vs. Arabic Generalization")

    comp_imgs = [
        p for p in [
            FIG_DIR / "improved_comparison.png",
            FIG_DIR / "improved_arabic_comparison.png",
            FIG_DIR / "cm_improved_negaware_yelp.png",
            FIG_DIR / "cm_improved_arabic.png",
            FIG_DIR / "cm_improved_yelp.png",
            FIG_DIR / "curves_improved_yelp_seed42.png",
            FIG_DIR / "curves_improved_arabic_seed42.png",
            FIG_DIR / "improved_paper_datasets.png",
        ] if p.exists()
    ]
    if comp_imgs:
        render_image_grid(comp_imgs, cols=2)

    improved_csvs = (
        sorted(p for p in METRICS_DIR.glob("*improved*.csv") if not p.name.endswith("_history.csv"))
        if METRICS_DIR.exists() else []
    )
    if improved_csvs:
        st.divider()
        section("Saved Benchmark CSVs")
        for csv_p in improved_csvs:
            html_table(pd.read_csv(csv_p))
            st.write("")

    st.divider()
    section("Paper Datasets (SST-2, MR, IMDb), L2 Ablation & DistilBERT Extension", "GloVe 6B multi-seed runs & additional experiments")
    paper_ext_df = pd.DataFrame([
        {
            "Dataset": "SST-2",
            "Paper Reported": "85.78%",
            "Paper Model (L2 on emb)": "79.17 ± 0.25% (3 seeds)",
            "No L2 on Embedding": "82.52 ± 0.40% (3 seeds)",
            "Improved 2L + Attn": "82.48 ± 0.45% (3 seeds)",
            "Frozen DistilBERT + BiLSTM": "87.86 ± 0.31% (3 seeds)",
        },
        {
            "Dataset": "MR",
            "Paper Reported": "80.50%",
            "Paper Model (L2 on emb)": "75.98 ± 0.29% (3 seeds)",
            "No L2 on Embedding": "78.01 ± 0.31% (3 seeds)",
            "Improved 2L + Attn": "78.07 ± 0.61% (3 seeds)",
            "Frozen DistilBERT + BiLSTM": "83.26 ± 0.12% (3 seeds)",
        },
        {
            "Dataset": "IMDb",
            "Paper Reported": "90.59%",
            "Paper Model (L2 on emb)": "89.16% (1 seed)",
            "No L2 on Embedding": "—",
            "Improved 2L + Attn": "91.10% (1 seed)",
            "Frozen DistilBERT + BiLSTM": "91.54% (1 seed)",
        },
    ])
    html_table(paper_ext_df)

    st.write("")
    section("SST-2 Validation Ablation of Extra Ideas", "Evaluated against pre-set 83.15% threshold (3 seeds unless noted)")
    sst2_ablation_df = pd.DataFrame([
        {"Idea (SST-2 Val)": "Reference: Improved model (CPU)", "Mean ± Std": "82.57 ± 0.58", "Status": "Frozen config"},
        {"Idea (SST-2 Val)": "Freeze embedding", "Mean ± Std": "83.07 ± 0.24", "Status": "Rejected (< 83.15)"},
        {"Idea (SST-2 Val)": "Residual connection (2 LSTM layers)", "Mean ± Std": "82.99 ± 0.42", "Status": "Rejected"},
        {"Idea (SST-2 Val)": "Freeze embedding + residual", "Mean ± Std": "82.91 ± 0.66", "Status": "Rejected"},
        {"Idea (SST-2 Val)": "Label smoothing 0.1 (seed 42)", "Mean ± Std": "83.03", "Status": "Not completed / no gain"},
        {"Idea (SST-2 Val)": "4-head attention (seed 42)", "Mean ± Std": "82.68", "Status": "Not completed / no gain"},
        {"Idea (SST-2 Val)": "Preprocessing (--prep sst)", "Mean ± Std": "82.38 ± 0.60", "Status": "Rejected"},
        {"Idea (SST-2 Val)": "Model ensembling", "Mean ± Std": "No consistent gain", "Status": "Rejected"},
    ])
    html_table(sst2_ablation_df)
    st.caption("Note: Removing embedding L2 explains most of the gain over the reproduced paper model; DistilBERT uses external pretrained weights and is reported separately.")

# ================= TAB 4: ARCHITECTURE & AUDIT ================= #
with tab4:
    col_arch, col_data = st.columns(2, gap="large")

    with col_arch:
        section("Network Architecture & Tensor Shapes", f"Active model: {backbone_name}")
        paper_stages = [
            ("Input Sequence", "(B, 250)", "Pre-padded / pre-truncated indices (<PAD>=0, <UNK>=1)"),
            ("Word Embedding", "(B, 250, 300)", "GloVe 840B 300d + Dropout(0.3)"),
            ("Custom BiLSTM", "(B, 250, 32)", "hidden_size=16/dir, variational recurrent dropout=0.3"),
            ("Dual Global Pool", "(B, 64)", "Concat(GlobalMaxPool(32), GlobalAvgPool(32))"),
            ("Linear Classifier", "(B,)", "Linear(64 -> 1) logits + BCEWithLogitsLoss"),
        ]
        improved_stages = [
            ("Input Sequence", "(B, 250 / 150)", "Pre-padded / pre-truncated indices (<PAD>=0, <UNK>=1)"),
            ("Word Embedding", "(B, L, 300)", "GloVe 840B 300d (EN) / FastText cc.ar.300 (AR) + Dropout(0.2)"),
            ("2-Layer BiLSTM", "(B, L, 64)", "2-layer BiLSTM with 32 units/direction, output shape (B, L, 64)"),
            ("Masked Attention", "(B, 64)", "Additive attention: Linear(64 -> 1) + padding mask + Softmax"),
            ("Classifier Head", "(B,)", "Dropout(0.2) -> Linear(64 -> 1) logits + BCEWithLogitsLoss"),
        ]
        stages = improved_stages if active_family == "improved" else paper_stages

        flow = '<div class="flow">'
        for i, (name, shape, spec) in enumerate(stages, 1):
            line = '<div class="stage-line"></div>' if i < len(stages) else ""
            flow += (
                f'<div class="stage"><div class="stage-rail"><div class="stage-n">{i}</div>{line}</div>'
                f'<div class="stage-card"><div class="stage-top"><span class="stage-name">{_html.escape(name)}</span>'
                f'<span class="shape">{_html.escape(shape)}</span></div>'
                f'<div class="stage-spec">{_html.escape(spec)}</div></div></div>'
            )
        flow += "</div>"
        st.markdown(compact(flow), unsafe_allow_html=True)

        section("Optimization Protocol", "src/train.py & configs/")
        st.markdown(compact("""
        <div class="opt">
            <div><b>Optimizer:</b> <code>RMSprop(lr=1e-4, alpha=0.9, eps=1e-7)</code></div>
            <div><b>Regularization:</b> Explicit L2 penalty <code>0.001</code> on embedding and LSTM weights added to loss</div>
            <div><b>Batch size &amp; seeds:</b> <code>64</code> · multi-seed <code>[42, 123, 2024]</code></div>
        </div>
        """), unsafe_allow_html=True)

    with col_data:
        section("Preprocessing & Dataset Audit")
        audit_df = pd.DataFrame([
            {"Metric": "Total Subset Size", "Yelp (Paper / Improved)": "60,000 reviews", "Arabic HARD Bonus": "38,000 reviews"},
            {"Metric": "Train / Val / Test", "Yelp (Paper / Improved)": "48,000 / 6,000 / 6,000", "Arabic HARD Bonus": "30,000 / 4,000 / 4,000"},
            {"Metric": "Pretrained Embeddings", "Yelp (Paper / Improved)": "GloVe 840B 300d", "Arabic HARD Bonus": "FastText cc.ar.300d"},
            {"Metric": "Empty Rows After Clean", "Yelp (Paper / Improved)": "0 (0.00%)", "Arabic HARD Bonus": "0 (0.00%)"},
            {"Metric": "Mean Token Length", "Yelp (Paper / Improved)": "67.8 / 69.8 words", "Arabic HARD Bonus": "~42 words"},
            {"Metric": "Fixed max_len", "Yelp (Paper / Improved)": "250 tokens", "Arabic HARD Bonus": "150 tokens"},
        ])
        html_table(audit_df)