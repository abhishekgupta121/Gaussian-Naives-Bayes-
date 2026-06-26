"""
╔══════════════════════════════════════════════════════════════╗
║   🏦  Bank Customer Attrition — ML Analytics Dashboard       ║
║   Model: Gaussian Naive Bayes  |  Built with Streamlit        ║
╚══════════════════════════════════════════════════════════════╝

Run:
    pip install streamlit scikit-learn seaborn matplotlib joblib plotly
    streamlit run bank_churn_dashboard.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle, io, os
import warnings
warnings.filterwarnings("ignore")

# ── Optional joblib (falls back to pickle) ──────────────
try:
    import joblib
except ModuleNotFoundError:
    joblib = None

# ── Matplotlib (non-interactive backend for cloud) ──────
import matplotlib
matplotlib.use("Agg")          # must be set before pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Seaborn ─────────────────────────────────────────────
import seaborn as sns

# ── scikit-learn ─────────────────────────────────────────
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve,
    accuracy_score, f1_score, precision_score, recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.preprocessing import label_binarize
from sklearn.calibration import calibration_curve

# ── SciPy ───────────────────────────────────────────────
from scipy.stats import norm


# ═══════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Bank Churn · GaussianNB Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════
#  DESIGN TOKENS  — deep-navy fintech palette
# ═══════════════════════════════════════════════════════
BG        = "#080C14"
SURFACE   = "#0E1420"
CARD      = "#131929"
BORDER    = "#1E2D45"
ACCENT    = "#3D9EFF"   # electric-blue
ACCENT2   = "#FF6B6B"   # coral-red  (attrition / danger)
GREEN     = "#22D3A4"   # teal-green (existing / safe)
GOLD      = "#F6A623"
PURPLE    = "#9B59FF"
TEXT      = "#E4EAF4"
MUTED     = "#5A6A80"

PALETTE   = [ACCENT, ACCENT2, GREEN, GOLD, PURPLE, "#FB923C", "#38BDF8"]

# ── Matplotlib global theme ──────────────────────────
def _mpl():
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    CARD,
        "axes.edgecolor":    BORDER,
        "axes.labelcolor":   MUTED,
        "xtick.color":       MUTED,
        "ytick.color":       MUTED,
        "text.color":        TEXT,
        "grid.color":        BORDER,
        "grid.linestyle":    "--",
        "grid.alpha":        .6,
        "legend.facecolor":  CARD,
        "legend.edgecolor":  BORDER,
        "font.family":       "DejaVu Sans",
    })
_mpl()

# ── Global CSS ───────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background: {BG} !important;
    color: {TEXT};
    font-family: 'Inter', sans-serif;
}}
[data-testid="stSidebar"] {{
    background: {SURFACE} !important;
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] * {{ color: {TEXT} !important; }}

/* ── KPI cards ── */
.kpi-wrap {{ display:flex; gap:14px; flex-wrap:wrap; margin-bottom:6px; }}
.kpi {{
    flex:1; min-width:130px;
    background:{CARD}; border:1px solid {BORDER};
    border-radius:14px; padding:18px 20px;
    position:relative; overflow:hidden;
    transition:transform .15s, box-shadow .15s;
}}
.kpi:hover {{ transform:translateY(-3px); box-shadow:0 8px 24px #0006; }}
.kpi::before {{
    content:''; position:absolute; top:0; left:0;
    width:100%; height:3px;
}}
.kpi-blue::before  {{ background:{ACCENT}; }}
.kpi-red::before   {{ background:{ACCENT2}; }}
.kpi-green::before {{ background:{GREEN}; }}
.kpi-gold::before  {{ background:{GOLD}; }}
.kpi-purple::before{{ background:{PURPLE}; }}
.kpi-val {{
    font-size:2rem; font-weight:800; line-height:1;
    margin-top:4px;
}}
.kpi-lbl {{ font-size:.72rem; color:{MUTED}; letter-spacing:.07em;
            text-transform:uppercase; margin-bottom:4px; }}
.kpi-sub {{ font-size:.78rem; color:{MUTED}; margin-top:4px; }}

/* ── Section heading ── */
.sec {{
    font-size:1.05rem; font-weight:700; color:{TEXT};
    border-left:3px solid {ACCENT}; padding-left:10px;
    margin:28px 0 14px;
}}

/* ── Hero banner ── */
.hero {{
    background: linear-gradient(135deg, {SURFACE} 0%, #0A1628 60%, #0D1F3C 100%);
    border:1px solid {BORDER}; border-radius:16px;
    padding:28px 32px; margin-bottom:28px;
    display:flex; align-items:center; gap:24px;
}}
.hero-icon {{ font-size:3.5rem; }}
.hero-title {{
    font-size:2.1rem; font-weight:800;
    background:linear-gradient(90deg, {ACCENT}, {GREEN});
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}}
.hero-sub {{ color:{MUTED}; font-size:.95rem; margin-top:4px; }}
.hero-badge {{
    display:inline-block; padding:4px 12px; border-radius:999px;
    font-size:.75rem; font-weight:700;
    background:{ACCENT}22; color:{ACCENT};
    border:1px solid {ACCENT}44; margin-top:10px; margin-right:6px;
}}

/* ── Risk chip ── */
.chip-red   {{ background:{ACCENT2}22; color:{ACCENT2}; border:1px solid {ACCENT2}44;
               padding:6px 18px; border-radius:999px; font-weight:700; font-size:1rem;}}
.chip-green {{ background:{GREEN}22;   color:{GREEN};   border:1px solid {GREEN}44;
               padding:6px 18px; border-radius:999px; font-weight:700; font-size:1rem;}}

/* ── Prediction result card ── */
.pred-card {{
    background:{CARD}; border:1px solid {BORDER};
    border-radius:14px; padding:28px; text-align:center;
}}
.pred-label {{ font-size:1.7rem; font-weight:800; margin:10px 0 4px; }}
.pred-conf  {{ font-size:1.1rem; color:{MUTED}; }}

/* ── File uploader ── */
[data-testid="stFileUploader"] {{
    border:2px dashed {ACCENT}55 !important;
    border-radius:12px; background:{CARD};
}}

/* ── Buttons ── */
.stButton > button {{
    background:{ACCENT}; color:#fff;
    border:none; border-radius:8px;
    font-weight:600; padding:9px 24px;
    transition:opacity .2s;
}}
.stButton > button:hover {{ opacity:.82; }}

/* ── Tab bar ── */
[data-baseweb="tab"] {{ color:{MUTED} !important; }}
[data-baseweb="tab"][aria-selected="true"] {{
    color:{ACCENT} !important;
    border-bottom:2px solid {ACCENT} !important;
}}

/* ── Scrollbar ── */
::-webkit-scrollbar {{ width:6px; height:6px; }}
::-webkit-scrollbar-track {{ background:{BG}; }}
::-webkit-scrollbar-thumb {{ background:{BORDER}; border-radius:3px; }}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════
def kpi(val, label, color="blue", sub=""):
    return f"""
    <div class="kpi kpi-{color}">
      <div class="kpi-lbl">{label}</div>
      <div class="kpi-val" style="color:var(--c,{ACCENT})">{val}</div>
      {"<div class='kpi-sub'>"+sub+"</div>" if sub else ""}
    </div>"""

def sec(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)

def fig_to_st(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ═══════════════════════════════════════════════════════
#  SYNTHETIC DATASET  (mirrors real BankChurners schema)
# ═══════════════════════════════════════════════════════
FEATURE_NAMES = [
    'CLIENTNUM','Customer_Age','Gender','Dependent_count','Education_Level',
    'Marital_Status','Income_Category','Card_Category','Months_on_book',
    'Total_Relationship_Count','Months_Inactive_12_mon','Contacts_Count_12_mon',
    'Credit_Limit','Total_Revolving_Bal','Avg_Open_To_Buy',
    'Total_Amt_Chng_Q4_Q1','Total_Trans_Amt','Total_Trans_Ct',
    'Total_Ct_Chng_Q4_Q1','Avg_Utilization_Ratio',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1',
    'Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2',
]
DISPLAY_NAMES = [
    'Client ID','Age','Gender','Dependents','Education',
    'Marital Status','Income Category','Card Category','Months on Book',
    'Relationship Count','Months Inactive','Contact Count',
    'Credit Limit','Revolving Balance','Avg Open-to-Buy',
    'Amt Chng Q4/Q1','Trans Amount','Trans Count',
    'Ct Chng Q4/Q1','Utilization Ratio',
    'NB Score 1','NB Score 2',
]
CLASSES = ['Attrited Customer', 'Existing Customer']

# Means from model theta_ (used to seed synthetic data)
MEANS = {
    'Attrited Customer': [
        735152880, 46.95, 0.42, 2.40, 3.11, 1.47, 2.95, 0.16,
        36.33, 3.28, 2.71, 2.98, 8128, 669, 7459, 0.70, 3017, 44.4,
        0.55, 0.16, 0.995, 0.005,
    ],
    'Existing Customer': [
        739893729, 46.18, 0.48, 2.32, 3.08, 1.45, 2.83, 0.18,
        35.85, 3.92, 2.28, 2.35, 8733, 1254, 7479, 0.77, 4667, 68.8,
        0.74, 0.29, 0.0002, 0.9998,
    ],
}

@st.cache_data
def make_synthetic_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for cls_idx, cls in enumerate(CLASSES):
        n_cls = int(n * (0.16 if cls_idx == 0 else 0.84))
        mu = MEANS[cls]
        stds = [1e6,8,0.5,1.5,1.5,0.8,1.5,0.4,10,1.5,1,1,5000,700,5000,
                0.2,2000,20,0.2,0.15,0.05,0.05]
        block = rng.normal(mu, stds, size=(n_cls, len(mu)))
        rows.append(block)
        labels.extend([cls_idx]*n_cls)
    X = np.vstack(rows)
    y = np.array(labels)
    return X, y

def _safe_load(file_or_path):
    """Load a .pkl/.joblib model — uses joblib if available, else pickle."""
    if joblib is not None:
        try:
            return joblib.load(file_or_path)
        except Exception:
            pass
    try:
        if isinstance(file_or_path, (str, bytes, os.PathLike)):
            with open(file_or_path, "rb") as f:
                return pickle.load(f)
        else:
            file_or_path.seek(0)
            return pickle.load(file_or_path)
    except Exception:
        return None

@st.cache_resource
def load_model_file(path):
    return _safe_load(path)


# ═══════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center;padding:14px 0 24px">
      <div style="font-size:3rem">🏦</div>
      <div style="font-weight:800;font-size:1.15rem;color:{TEXT}">Churn Analytics</div>
      <div style="color:{MUTED};font-size:.8rem">Gaussian Naive Bayes</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f'<div style="color:{MUTED};font-size:.72rem;font-weight:600;letter-spacing:.07em;margin-bottom:6px">MODEL FILE</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload .pkl / .joblib", type=["pkl","joblib"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f'<div style="color:{MUTED};font-size:.72rem;font-weight:600;letter-spacing:.07em;margin-bottom:6px">TEST SPLIT</div>', unsafe_allow_html=True)
    test_sz = st.slider("", 0.10, 0.40, 0.20, 0.05, label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f'<div style="color:{MUTED};font-size:.72rem;font-weight:600;letter-spacing:.07em;margin-bottom:6px">CROSS-VALIDATION FOLDS</div>', unsafe_allow_html=True)
    cv_folds = st.slider(" ", 3, 10, 5, label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f'<div style="color:{MUTED};font-size:.72rem;font-weight:600;letter-spacing:.07em;margin-bottom:6px">SYNTHETIC DATASET SIZE</div>', unsafe_allow_html=True)
    n_data = st.select_slider("  ", options=[500,1000,2000,5000,10000], value=2000, label_visibility="collapsed")

    st.markdown("---")
    run = st.button("⚡  Run Full Analysis", use_container_width=True)

    st.markdown("---")
    st.markdown(f"""
    <div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;padding:14px;font-size:.8rem;color:{MUTED}">
      <b style="color:{TEXT}">Dataset</b><br>Bank Churners<br>
      <b style="color:{TEXT}">Model</b><br>GaussianNB<br>
      <b style="color:{TEXT}">Target</b><br>Attrited / Existing<br>
      <b style="color:{TEXT}">Features</b><br>22 (incl. NB score columns)
    </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  HERO BANNER
# ═══════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero">
  <div class="hero-icon">🏦</div>
  <div>
    <div class="hero-title">Bank Customer Attrition Dashboard</div>
    <div class="hero-sub">
      Gaussian Naive Bayes · Binary Classification · 22 Features · 2 Classes
    </div>
    <div>
      <span class="hero-badge">GaussianNB</span>
      <span class="hero-badge">Customer Churn</span>
      <span class="hero-badge">Real-time Predict</span>
      <span class="hero-badge">22 Features</span>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
#  LOAD MODEL
# ═══════════════════════════════════════════════════════
MODEL_PATH = "/mnt/user-data/uploads/Gaussian_Naive_Bayes.pkl"
model = None

if uploaded:
    try:
        model = _safe_load(uploaded)
        if model is not None:
            st.toast("✅ Model loaded from uploaded file", icon="🏦")
        else:
            st.error("Could not load model. Ensure it is a valid GaussianNB .pkl file.")
    except Exception as e:
        st.error(f"Could not load: {e}")

if model is None and os.path.exists(MODEL_PATH):
    model = load_model_file(MODEL_PATH)

if model is None:
    model = GaussianNB()   # fallback: untrained; will fit on synthetic below


# ═══════════════════════════════════════════════════════
#  PREPARE DATA & FIT IF NEEDED
# ═══════════════════════════════════════════════════════
X_all, y_all = make_synthetic_data(n_data)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_all, y_all, test_size=test_sz, random_state=42, stratify=y_all)

# If we loaded a pretrained model use it; otherwise train on synthetic
if not hasattr(model, "class_prior_"):
    model.fit(X_tr, y_tr)

y_pred  = model.predict(X_te)
y_prob  = model.predict_proba(X_te)
acc     = accuracy_score(y_te, y_pred)
f1      = f1_score(y_te, y_pred, average="weighted")
prec    = precision_score(y_te, y_pred, average="weighted", zero_division=0)
rec     = recall_score(y_te, y_pred, average="weighted", zero_division=0)
cv_sc   = cross_val_score(model, X_all, y_all, cv=cv_folds, scoring="accuracy")
auc_val = auc(*roc_curve(y_te, y_prob[:, 0], pos_label=0)[:2])


# ═══════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════
t1, t2, t3, t4, t5 = st.tabs([
    "📊 Overview",
    "🔬 Model Diagnostics",
    "🧬 Feature Intelligence",
    "🎯 Live Prediction",
    "📂 Data Explorer",
])


# ────────────────────────────────────────────────────────
#  TAB 1 — OVERVIEW
# ────────────────────────────────────────────────────────
with t1:

    # ── KPI row ──
    st.markdown('<div class="kpi-wrap">', unsafe_allow_html=True)
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.markdown(kpi(f"{acc:.1%}",  "Accuracy",  "blue",  f"Test n={len(y_te)}"), unsafe_allow_html=True)
    c2.markdown(kpi(f"{f1:.1%}",   "F1 Score",  "green", "Weighted"), unsafe_allow_html=True)
    c3.markdown(kpi(f"{prec:.1%}", "Precision", "gold",  "Weighted"), unsafe_allow_html=True)
    c4.markdown(kpi(f"{rec:.1%}",  "Recall",    "purple","Weighted"), unsafe_allow_html=True)
    c5.markdown(kpi(f"{auc_val:.3f}", "ROC-AUC", "red",  "Attrited"), unsafe_allow_html=True)
    c6.markdown(kpi(f"{cv_sc.mean():.1%}", f"CV-{cv_folds} Mean", "blue", f"±{cv_sc.std():.3f}"), unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    # ── Confusion Matrix ──
    with col_l:
        sec("Confusion Matrix")
        cm = confusion_matrix(y_te, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        cmap = sns.color_palette([SURFACE, ACCENT], as_cmap=True)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Attrited","Existing"],
                    yticklabels=["Attrited","Existing"],
                    linewidths=1, linecolor=BG,
                    annot_kws={"size":14,"weight":"bold"},
                    ax=ax, cbar=False)
        ax.set_xlabel("Predicted", fontsize=10, labelpad=8)
        ax.set_ylabel("Actual", fontsize=10, labelpad=8)
        # annotate cells
        tn,fp,fn,tp = cm.ravel()
        for (val,txt,r,c) in [(tn,"TN",0,0),(fp,"FP",0,1),(fn,"FN",1,0),(tp,"TP",1,1)]:
            ax.text(c+0.5, r+0.78, txt, ha="center", va="center",
                    color=MUTED, fontsize=8)
        fig.tight_layout()
        fig_to_st(fig)

    # ── Cross-Validation ──
    with col_r:
        sec(f"Cross-Validation ({cv_folds}-Fold)")
        fig, ax = plt.subplots(figsize=(5, 4))
        fold_labels = [f"Fold {i+1}" for i in range(cv_folds)]
        bar_colors = [GREEN if v >= cv_sc.mean() else ACCENT2 for v in cv_sc]
        bars = ax.bar(fold_labels, cv_sc, color=bar_colors, width=0.5, zorder=3)
        ax.axhline(cv_sc.mean(), color=GOLD, ls="--", lw=1.8,
                   label=f"Mean = {cv_sc.mean():.4f}")
        ax.axhspan(cv_sc.mean()-cv_sc.std(), cv_sc.mean()+cv_sc.std(),
                   alpha=.08, color=GOLD, label=f"±1σ={cv_sc.std():.4f}")
        ax.set_ylim(max(0, cv_sc.min()-.05), 1.03)
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=8)
        ax.grid(axis="y", zorder=0)
        for b, v in zip(bars, cv_sc):
            ax.text(b.get_x()+b.get_width()/2, v+.004,
                    f"{v:.3f}", ha="center", fontsize=8.5, color=TEXT)
        fig.tight_layout()
        fig_to_st(fig)

    # ── Learning Curve ──
    sec("Learning Curve — Training vs Validation Accuracy")
    train_sizes, train_sc, val_sc = learning_curve(
        model, X_all, y_all, cv=5, n_jobs=-1,
        train_sizes=np.linspace(.08, 1.0, 9), scoring="accuracy")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(train_sizes,
                    train_sc.mean(1)-train_sc.std(1),
                    train_sc.mean(1)+train_sc.std(1), alpha=.12, color=ACCENT)
    ax.fill_between(train_sizes,
                    val_sc.mean(1)-val_sc.std(1),
                    val_sc.mean(1)+val_sc.std(1), alpha=.12, color=ACCENT2)
    ax.plot(train_sizes, train_sc.mean(1), "o-", color=ACCENT,
            lw=2, ms=5, label="Train Score")
    ax.plot(train_sizes, val_sc.mean(1),   "o-", color=ACCENT2,
            lw=2, ms=5, label="Validation Score")
    ax.set_xlabel("Training examples"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid()
    fig.tight_layout()
    fig_to_st(fig)

    # ── Class distribution ──
    sec("Class Distribution in Test Set")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        fig, ax = plt.subplots(figsize=(4, 3))
        vals = [np.sum(y_te==0), np.sum(y_te==1)]
        wedge_props = {"width":0.45, "edgecolor":BG, "linewidth":2}
        ax.pie(vals, labels=CLASSES, colors=[ACCENT2, GREEN],
               autopct="%1.1f%%", startangle=90,
               wedgeprops=wedge_props, textprops={"color":TEXT,"fontsize":9})
        ax.set_title("Actual Labels", color=TEXT, fontsize=10)
        fig.tight_layout()
        fig_to_st(fig)

    with col_b:
        fig, ax = plt.subplots(figsize=(4, 3))
        pred_vals = [np.sum(y_pred==0), np.sum(y_pred==1)]
        ax.pie(pred_vals, labels=CLASSES, colors=[ACCENT2, GREEN],
               autopct="%1.1f%%", startangle=90,
               wedgeprops=wedge_props, textprops={"color":TEXT,"fontsize":9})
        ax.set_title("Predicted Labels", color=TEXT, fontsize=10)
        fig.tight_layout()
        fig_to_st(fig)

    with col_c:
        # Probability histogram
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.hist(y_prob[:,0][y_te==0], bins=25, color=ACCENT2,
                alpha=.7, label="Attrited", density=True)
        ax.hist(y_prob[:,0][y_te==1], bins=25, color=GREEN,
                alpha=.7, label="Existing", density=True)
        ax.set_xlabel("P(Attrited)")
        ax.set_ylabel("Density")
        ax.set_title("Score Separation", color=TEXT, fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig_to_st(fig)


# ────────────────────────────────────────────────────────
#  TAB 2 — MODEL DIAGNOSTICS
# ────────────────────────────────────────────────────────
with t2:

    col_roc, col_pr = st.columns(2)

    # ── ROC Curve ──
    with col_roc:
        sec("ROC Curve")
        fpr, tpr, thr = roc_curve(y_te, y_prob[:,0], pos_label=0)
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(fpr, tpr, color=ACCENT, lw=2.5,
                label=f"GaussianNB  (AUC = {roc_auc:.4f})")
        ax.fill_between(fpr, tpr, alpha=.08, color=ACCENT)
        ax.plot([0,1],[0,1],"--", color=MUTED, lw=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Receiver Operating Characteristic", color=TEXT)
        ax.legend()
        ax.grid()
        fig.tight_layout()
        fig_to_st(fig)

    # ── Precision-Recall ──
    with col_pr:
        sec("Precision–Recall Curve")
        p, r, _ = precision_recall_curve(y_te, y_prob[:,0], pos_label=0)
        pr_auc = auc(r, p)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(r, p, color=ACCENT2, lw=2.5,
                label=f"AP = {pr_auc:.4f}")
        ax.fill_between(r, p, alpha=.08, color=ACCENT2)
        base = np.sum(y_te==0)/len(y_te)
        ax.axhline(base, ls="--", color=MUTED, lw=1, label=f"Baseline={base:.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve  (Attrited class)", color=TEXT)
        ax.legend()
        ax.grid()
        fig.tight_layout()
        fig_to_st(fig)

    # ── Per-class report bars ──
    sec("Per-Class Classification Report")
    report = classification_report(y_te, y_pred,
                                   target_names=CLASSES, output_dict=True)
    df_rep = (pd.DataFrame(report).T
                .loc[CLASSES, ["precision","recall","f1-score","support"]]
                .round(4))
    df_rep["support"] = df_rep["support"].astype(int)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(2); w = 0.22
    metrics_colors = [ACCENT, ACCENT2, GREEN]
    for j, (m, col_) in enumerate(zip(["precision","recall","f1-score"], metrics_colors)):
        bars = ax.bar(x + j*w, df_rep[m].values, w, label=m.title(),
                      color=col_, alpha=.87, zorder=3)
        for b, v in zip(bars, df_rep[m].values):
            ax.text(b.get_x()+b.get_width()/2, v+.007,
                    f"{v:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x+w)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", zorder=0)
    ax.set_title("Precision · Recall · F1 by Class", color=TEXT)
    fig.tight_layout()
    fig_to_st(fig)

    st.dataframe(
        df_rep.style
              .background_gradient(cmap="Blues",  subset=["precision"])
              .background_gradient(cmap="Greens", subset=["recall"])
              .background_gradient(cmap="Purples",subset=["f1-score"])
              .format({"precision":"{:.4f}","recall":"{:.4f}",
                       "f1-score":"{:.4f}","support":"{:,}"}),
        use_container_width=True
    )

    # ── Calibration curve ──
    sec("Probability Calibration  (Attrited class)")
    fig, ax = plt.subplots(figsize=(11, 3.5))
    try:
        frac_pos, mean_pred = calibration_curve(y_te, y_prob[:,0],
                                                 pos_label=0, n_bins=10)
        ax.plot(mean_pred, frac_pos, "o-", color=ACCENT, lw=2.2,
                ms=6, label="GaussianNB")
        ax.plot([0,1],[0,1],"--", color=MUTED, lw=1.2, label="Perfect")
        ax.fill_between([0,1],[0,1],[0,0], alpha=.03, color=MUTED)
    except Exception:
        ax.text(0.5, 0.5, "Need ≥10 bins — increase dataset size",
                ha="center", va="center", color=MUTED)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curve", color=TEXT)
    ax.legend(); ax.grid()
    fig.tight_layout()
    fig_to_st(fig)


# ────────────────────────────────────────────────────────
#  TAB 3 — FEATURE INTELLIGENCE  (enriched)
# ────────────────────────────────────────────────────────
with t3:

    theta = model.theta_   # shape (2, 22)
    feat_short = [
        "ClientID","Age","Gender","Dependents","Education","Marital",
        "Income","Card","MonthsBook","Relationships","Inactive",
        "Contacts","CreditLim","RevolvBal","OpenBuy",
        "AmtChng","TransAmt","TransCt","CtChng","UtilRatio",
        "NB_Score1","NB_Score2",
    ]
    N_FEATS = len(feat_short)

    # ── Pre-compute KL divergence for all features ──────
    def kl_gaussian(mu1, s1, mu2, s2):
        return (np.log(s2 / (s1 + 1e-12)) +
                (s1**2 + (mu1 - mu2)**2) / (2 * s2**2 + 1e-12) - 0.5)

    kl_vals = []
    for fi in range(N_FEATS):
        mu1, s1 = model.theta_[0, fi], np.sqrt(model.var_[0, fi])
        mu2, s2 = model.theta_[1, fi], np.sqrt(model.var_[1, fi])
        kl = (kl_gaussian(mu1, s1, mu2, s2) + kl_gaussian(mu2, s2, mu1, s1)) / 2
        kl_vals.append(kl)
    kl_arr   = np.array(kl_vals)
    kl_norm  = kl_arr / (kl_arr.max() + 1e-12) * 100   # 0-100 score

    delta     = theta[1] - theta[0]                       # Existing – Attrited
    abs_delta = np.abs(delta)

    # ══════════════════════════════════════════════════════
    #  ROW 0 — KPI summary chips
    # ══════════════════════════════════════════════════════
    sec("🧠 Feature Intelligence Overview")
    top3_idx = np.argsort(kl_arr)[::-1][:3]
    st.markdown(f"""
    <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:6px">
      <div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;
                  padding:12px 18px;flex:1;min-width:160px">
        <div style="color:{MUTED};font-size:.72rem;letter-spacing:.06em">TOP DISCRIMINATOR</div>
        <div style="color:{ACCENT};font-size:1.1rem;font-weight:800;margin-top:4px">
          {feat_short[top3_idx[0]]}
        </div>
        <div style="color:{MUTED};font-size:.78rem">KL = {kl_arr[top3_idx[0]]:.3f}</div>
      </div>
      <div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;
                  padding:12px 18px;flex:1;min-width:160px">
        <div style="color:{MUTED};font-size:.72rem;letter-spacing:.06em">2ND DISCRIMINATOR</div>
        <div style="color:{ACCENT2};font-size:1.1rem;font-weight:800;margin-top:4px">
          {feat_short[top3_idx[1]]}
        </div>
        <div style="color:{MUTED};font-size:.78rem">KL = {kl_arr[top3_idx[1]]:.3f}</div>
      </div>
      <div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;
                  padding:12px 18px;flex:1;min-width:160px">
        <div style="color:{MUTED};font-size:.72rem;letter-spacing:.06em">3RD DISCRIMINATOR</div>
        <div style="color:{GREEN};font-size:1.1rem;font-weight:800;margin-top:4px">
          {feat_short[top3_idx[2]]}
        </div>
        <div style="color:{MUTED};font-size:.78rem">KL = {kl_arr[top3_idx[2]]:.3f}</div>
      </div>
      <div style="background:{CARD};border:1px solid {BORDER};border-radius:10px;
                  padding:12px 18px;flex:1;min-width:160px">
        <div style="color:{MUTED};font-size:.72rem;letter-spacing:.06em">FEATURES ANALYSED</div>
        <div style="color:{GOLD};font-size:1.1rem;font-weight:800;margin-top:4px">
          {N_FEATS}
        </div>
        <div style="color:{MUTED};font-size:.78rem">22 total features</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════
    #  ROW 1 — KL Discriminability radial + pie share
    # ══════════════════════════════════════════════════════
    sec("📊 Feature Discriminability — KL Divergence")
    r1c1, r1c2 = st.columns([2, 1])

    with r1c1:
        # Gradient horizontal bar chart (top 15 by KL)
        top15_idx = np.argsort(kl_arr)[::-1][:15]
        fig, ax = plt.subplots(figsize=(9, 5))
        bar_colors = plt.cm.plasma(np.linspace(0.25, 0.92, 15))
        bars = ax.barh(
            [feat_short[i] for i in top15_idx[::-1]],
            kl_arr[top15_idx[::-1]],
            color=bar_colors, height=0.62, zorder=3
        )
        for b, v in zip(bars, kl_arr[top15_idx[::-1]]):
            ax.text(v + kl_arr.max() * 0.01, b.get_y() + b.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlabel("Symmetric KL Divergence  (higher → more discriminative)")
        ax.set_title("Top-15 Feature Discriminability Score", color=TEXT, fontsize=10)
        ax.grid(axis="x", zorder=0)
        ax.set_facecolor(CARD)
        fig.tight_layout()
        fig_to_st(fig)

    with r1c2:
        # Pie — share of total KL power by feature group
        groups = {
            "Transaction\nBehaviour": [16, 17, 18],   # TransAmt, TransCt, CtChng
            "Account\nActivity":      [10, 11, 9],    # Inactive, Contacts, Relationships
            "Financial\nProfile":     [12, 13, 14],   # CreditLim, RevolvBal, OpenBuy
            "Demographics":           [1, 2, 3, 4, 5, 6],
            "Other":                  [0, 7, 8, 15, 19, 20, 21],
        }
        grp_kl = {k: kl_arr[v].sum() for k, v in groups.items()}
        grp_labels = list(grp_kl.keys())
        grp_vals   = list(grp_kl.values())
        grp_colors = [ACCENT, ACCENT2, GREEN, GOLD, PURPLE]

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        wedges, texts, autotexts = ax.pie(
            grp_vals, labels=None,
            colors=grp_colors,
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.78,
            wedgeprops={"edgecolor": BG, "linewidth": 2, "width": 0.55},
        )
        for at in autotexts:
            at.set_color(TEXT); at.set_fontsize(8); at.set_fontweight("bold")
        ax.legend(wedges, grp_labels, loc="lower center",
                  bbox_to_anchor=(0.5, -0.18), ncol=2,
                  fontsize=7.5, frameon=False,
                  labelcolor=TEXT)
        ax.set_title("KL Power by Feature Group", color=TEXT, fontsize=10, pad=14)
        fig.tight_layout()
        fig_to_st(fig)

    # ══════════════════════════════════════════════════════
    #  ROW 2 — Delta bar + Donut breakdown
    # ══════════════════════════════════════════════════════
    sec("📉 Feature Mean Δ  (Existing – Attrited)")
    r2c1, r2c2 = st.columns([2, 1])

    with r2c1:
        top_n   = 15
        idx_top = np.argsort(abs_delta)[::-1][:top_n]
        fig, ax = plt.subplots(figsize=(9, 5))
        bar_clrs = [GREEN if delta[i] > 0 else ACCENT2 for i in idx_top]
        bars = ax.barh(
            [feat_short[i] for i in idx_top[::-1]],
            delta[idx_top[::-1]],
            color=[GREEN if delta[i] > 0 else ACCENT2 for i in idx_top[::-1]],
            height=0.62, zorder=3
        )
        ax.axvline(0, color=MUTED, lw=1.2)
        for b, i in zip(bars, idx_top[::-1]):
            v = delta[i]
            offset = abs_delta.max() * 0.02
            ax.text(v + (offset if v >= 0 else -offset),
                    b.get_y() + b.get_height() / 2,
                    f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                    fontsize=7.5, color=TEXT)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=GREEN, label="Higher in Existing"),
                            Patch(color=ACCENT2, label="Higher in Attrited")],
                  fontsize=8, frameon=False, labelcolor=TEXT)
        ax.set_xlabel("Δ Mean")
        ax.set_title(f"Top-{top_n} Feature Mean Differences between Classes", color=TEXT, fontsize=10)
        ax.grid(axis="x", zorder=0)
        fig.tight_layout()
        fig_to_st(fig)

    with r2c2:
        # Donut — how many features lean toward each class
        n_existing  = int(np.sum(delta > 0))
        n_attrited  = int(np.sum(delta < 0))
        n_neutral   = N_FEATS - n_existing - n_attrited
        donut_vals   = [n_existing, n_attrited, n_neutral]
        donut_labels = ["Higher in\nExisting", "Higher in\nAttrited", "Neutral"]
        donut_colors = [GREEN, ACCENT2, MUTED]

        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        wedges, texts, autotexts = ax.pie(
            donut_vals, labels=None,
            colors=donut_colors,
            autopct=lambda p: f"{p:.1f}%\n({int(round(p*N_FEATS/100))})",
            startangle=90,
            pctdistance=0.72,
            wedgeprops={"edgecolor": BG, "linewidth": 2, "width": 0.5},
        )
        for at in autotexts:
            at.set_color(TEXT); at.set_fontsize(8); at.set_fontweight("bold")
        ax.legend(wedges, donut_labels, loc="lower center",
                  bbox_to_anchor=(0.5, -0.14), ncol=3,
                  fontsize=7.5, frameon=False, labelcolor=TEXT)
        ax.set_title("Feature Direction Split", color=TEXT, fontsize=10, pad=14)
        fig.tight_layout()
        fig_to_st(fig)

    # ══════════════════════════════════════════════════════
    #  ROW 3 — Feature Means Heatmap + Radar chart
    # ══════════════════════════════════════════════════════
    sec("🗺️ Feature Mean Heatmap & Radar Profile")
    r3c1, r3c2 = st.columns([1, 1])

    with r3c1:
        theta_range = theta.max(0, keepdims=True) - theta.min(0, keepdims=True)
        theta_norm  = (theta - theta.min(0, keepdims=True)) / (theta_range + 1e-9)
        df_theta    = pd.DataFrame(theta_norm.T, index=feat_short, columns=CLASSES)
        fig, ax = plt.subplots(figsize=(5, 8))
        sns.heatmap(df_theta, annot=True, fmt=".2f", cmap="RdYlGn",
                    linewidths=.4, linecolor=BG, ax=ax,
                    cbar_kws={"shrink": .5, "label": "Normalised Mean"},
                    annot_kws={"size": 7})
        ax.set_title("Normalised Feature Means\n(0 = lower class, 1 = higher class)",
                     color=TEXT, fontsize=9, pad=10)
        ax.set_xticklabels(CLASSES, rotation=15, ha="right", fontsize=9)
        fig.tight_layout()
        fig_to_st(fig)

    with r3c2:
        # Radar chart for top-10 KL features
        top10_radar = np.argsort(kl_arr)[::-1][:10]
        radar_labels = [feat_short[i] for i in top10_radar]
        radar_attrited = theta_norm[0, top10_radar]
        radar_existing = theta_norm[1, top10_radar]

        N_r = len(radar_labels)
        angles = np.linspace(0, 2 * np.pi, N_r, endpoint=False).tolist()
        angles += angles[:1]
        r_att = radar_attrited.tolist() + [radar_attrited[0]]
        r_exi = radar_existing.tolist() + [radar_existing[0]]

        fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"polar": True})
        ax.set_facecolor(CARD)
        fig.patch.set_facecolor(BG)
        ax.plot(angles, r_att, color=ACCENT2, lw=2, label="Attrited")
        ax.fill(angles, r_att, color=ACCENT2, alpha=0.15)
        ax.plot(angles, r_exi, color=GREEN,   lw=2, label="Existing")
        ax.fill(angles, r_exi, color=GREEN,   alpha=0.15)
        ax.set_thetagrids(np.degrees(angles[:-1]), radar_labels,
                          fontsize=7.5, color=TEXT)
        ax.set_ylim(0, 1)
        ax.set_yticklabels([]); ax.grid(color=BORDER, lw=0.8)
        ax.spines["polar"].set_color(BORDER)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15),
                  fontsize=8, frameon=False, labelcolor=TEXT)
        ax.set_title("Radar: Top-10 Features\n(normalised means per class)",
                     color=TEXT, fontsize=9, pad=20)
        fig.tight_layout()
        fig_to_st(fig)

    # ══════════════════════════════════════════════════════
    #  ROW 4 — Gaussian Likelihood Curves (2 rows × 4)
    # ══════════════════════════════════════════════════════
    sec("🔔 Gaussian Likelihood Curves — Top 8 Discriminating Features")
    KEY_FEATS = np.argsort(kl_arr)[::-1][:8]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    axes_flat = axes.flatten()
    for ax, fi in zip(axes_flat, KEY_FEATS):
        mu_arr = [model.theta_[ci, fi] for ci in range(2)]
        sig_arr = [np.sqrt(model.var_[ci, fi]) for ci in range(2)]
        spread = max(sig_arr) * 3.5
        lo = min(mu_arr) - spread
        hi = max(mu_arr) + spread
        x  = np.linspace(lo, hi, 500)
        for ci, (cls, col_) in enumerate(zip(CLASSES, [ACCENT2, GREEN])):
            y = norm.pdf(x, mu_arr[ci], sig_arr[ci])
            ax.plot(x, y, color=col_, lw=2.2)
            ax.fill_between(x, y, alpha=0.12, color=col_)
            ax.axvline(mu_arr[ci], color=col_, lw=1, ls="--", alpha=0.7)
        ax.set_title(feat_short[fi], color=TEXT, fontsize=9, fontweight="bold")
        ax.set_yticks([])
        ax.grid(alpha=0.4)
        ax.set_facecolor(CARD)
        # KL badge
        ax.text(0.97, 0.95, f"KL={kl_arr[fi]:.2f}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=GOLD,
                bbox=dict(boxstyle="round,pad=0.3", fc=CARD, ec=BORDER, lw=0.8))
    # shared legend on first axis
    axes_flat[0].legend(
        [plt.Line2D([0],[0],color=ACCENT2,lw=2),
         plt.Line2D([0],[0],color=GREEN,lw=2)],
        CLASSES, fontsize=7, frameon=False, labelcolor=TEXT
    )
    fig.suptitle("Per-class Gaussian Likelihoods (dashed = class mean)",
                 color=TEXT, fontsize=11, y=1.01)
    fig.tight_layout()
    fig_to_st(fig)

    # ══════════════════════════════════════════════════════
    #  ROW 5 — Discriminability score pie + variance bar
    # ══════════════════════════════════════════════════════
    sec("📐 Feature Variance & Importance Share")
    r5c1, r5c2 = st.columns(2)

    with r5c1:
        # Stacked variance comparison bar
        top12_idx = np.argsort(kl_arr)[::-1][:12]
        var_att = np.sqrt(model.var_[0, top12_idx])
        var_exi = np.sqrt(model.var_[1, top12_idx])
        labels12 = [feat_short[i] for i in top12_idx]
        x12 = np.arange(len(labels12))
        fig, ax = plt.subplots(figsize=(7, 4))
        w = 0.38
        ax.bar(x12 - w/2, var_att, w, label="Attrited σ",  color=ACCENT2, alpha=0.85, zorder=3)
        ax.bar(x12 + w/2, var_exi, w, label="Existing σ",  color=GREEN,   alpha=0.85, zorder=3)
        ax.set_xticks(x12)
        ax.set_xticklabels(labels12, rotation=40, ha="right", fontsize=7.5)
        ax.set_ylabel("Std Deviation (σ)")
        ax.set_title("Per-class Feature Std Deviation (Top-12 by KL)", color=TEXT, fontsize=9)
        ax.legend(fontsize=8, frameon=False, labelcolor=TEXT)
        ax.grid(axis="y", zorder=0)
        fig.tight_layout()
        fig_to_st(fig)

    with r5c2:
        # Pie — normalised KL share for top-8 features individually
        top8_idx  = np.argsort(kl_arr)[::-1][:8]
        top8_kl   = kl_arr[top8_idx]
        other_kl  = kl_arr.sum() - top8_kl.sum()
        pie_vals  = np.append(top8_kl, other_kl)
        pie_lbls  = [feat_short[i] for i in top8_idx] + ["Others"]
        pie_clrs  = [*plt.cm.tab10(np.linspace(0, 0.8, 8)), MUTED]

        fig, ax = plt.subplots(figsize=(5, 5))
        wedges, _, autotexts = ax.pie(
            pie_vals, labels=None,
            colors=pie_clrs,
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.78,
            wedgeprops={"edgecolor": BG, "linewidth": 1.5, "width": 0.6},
        )
        for at in autotexts:
            at.set_color(TEXT); at.set_fontsize(7.5); at.set_fontweight("bold")
        ax.legend(wedges, pie_lbls, loc="lower center",
                  bbox_to_anchor=(0.5, -0.2), ncol=3,
                  fontsize=7, frameon=False, labelcolor=TEXT)
        ax.set_title("KL Importance Share — Top-8 Features vs Rest",
                     color=TEXT, fontsize=9, pad=12)
        fig.tight_layout()
        fig_to_st(fig)

    # ══════════════════════════════════════════════════════
    #  ROW 6 — Discriminability score table
    # ══════════════════════════════════════════════════════
    sec("📋 Full Feature Discriminability Table")
    df_disc = pd.DataFrame({
        "Feature":           feat_short,
        "Mean (Attrited)":   theta[0].round(4),
        "Mean (Existing)":   theta[1].round(4),
        "Δ Mean":            delta.round(4),
        "Std (Attrited)":    np.sqrt(model.var_[0]).round(4),
        "Std (Existing)":    np.sqrt(model.var_[1]).round(4),
        "KL Divergence":     kl_arr.round(4),
        "Importance Score":  kl_norm.round(1),
    }).sort_values("KL Divergence", ascending=False).reset_index(drop=True)

    st.dataframe(
        df_disc.style
               .background_gradient(cmap="plasma",   subset=["KL Divergence"])
               .background_gradient(cmap="RdYlGn",   subset=["Importance Score"])
               .background_gradient(cmap="coolwarm", subset=["Δ Mean"])
               .format({
                   "Mean (Attrited)": "{:.3f}",
                   "Mean (Existing)": "{:.3f}",
                   "Δ Mean":          "{:+.3f}",
                   "Std (Attrited)":  "{:.3f}",
                   "Std (Existing)":  "{:.3f}",
                   "KL Divergence":   "{:.4f}",
                   "Importance Score":"{:.1f}",
               }),
        use_container_width=True,
        height=420,
    )


# ────────────────────────────────────────────────────────
#  TAB 4 — LIVE PREDICTION
# ────────────────────────────────────────────────────────
with t4:

    sec("Customer Profile — Adjust Inputs")

    # Friendly input widgets based on real domain knowledge
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f'<div style="color:{ACCENT};font-size:.8rem;font-weight:700;margin-bottom:6px">DEMOGRAPHICS</div>', unsafe_allow_html=True)
        age              = st.slider("Customer Age",         18, 80, 46)
        gender           = st.selectbox("Gender",           ["Male (0)","Female (1)"])
        dependents       = st.slider("Dependent Count",      0, 5, 2)
        education        = st.selectbox("Education Level",  ["Uneducated(1)","High School(2)","Graduate(3)","College(4)","Post-Grad(5)","Doctorate(6)"])
        marital          = st.selectbox("Marital Status",   ["Married(1)","Single(2)","Divorced(3)"])
        income           = st.selectbox("Income Category",  ["<$40K(1)","$40K-60K(2)","$60K-80K(3)","$80K-120K(4)",">$120K(5)"])

    with col2:
        st.markdown(f'<div style="color:{ACCENT};font-size:.8rem;font-weight:700;margin-bottom:6px">ACCOUNT DETAILS</div>', unsafe_allow_html=True)
        card_cat         = st.selectbox("Card Category",    ["Blue(0)","Silver(1)","Gold(2)","Platinum(3)"])
        months_book      = st.slider("Months on Book",       1, 60, 36)
        rel_count        = st.slider("Total Relationship Count", 1, 6, 4)
        months_inactive  = st.slider("Months Inactive (12m)", 0, 6, 2)
        contacts         = st.slider("Contacts Count (12m)", 0, 6, 2)
        credit_limit     = st.number_input("Credit Limit ($)", 1000, 35000, 8500, 500)

    with col3:
        st.markdown(f'<div style="color:{ACCENT};font-size:.8rem;font-weight:700;margin-bottom:6px">TRANSACTION BEHAVIOUR</div>', unsafe_allow_html=True)
        revolving_bal    = st.number_input("Total Revolving Bal ($)", 0, 3000, 1000, 50)
        open_to_buy      = st.number_input("Avg Open-to-Buy ($)", 0, 35000, 7000, 500)
        amt_chng         = st.slider("Amt Chng Q4/Q1",    0.0, 3.5, 0.75, 0.01)
        trans_amt        = st.number_input("Total Trans Amount ($)", 500, 20000, 4500, 100)
        trans_ct         = st.slider("Total Trans Count", 10, 140, 65)
        ct_chng          = st.slider("Ct Chng Q4/Q1",    0.0, 3.5, 0.70, 0.01)
        util_ratio       = st.slider("Avg Utilization Ratio", 0.0, 1.0, 0.28, 0.01)

    # derive NB score proxy cols (use model's own prior)
    nb1_proxy = model.class_prior_[0]
    nb2_proxy = model.class_prior_[1]

    gender_val   = 0 if "Male" in gender else 1
    card_val     = int(card_cat.split("(")[1][0])
    edu_val      = int(education.split("(")[1][0])
    marital_val  = int(marital.split("(")[1][0])
    income_val   = int(income.split("(")[1][0])

    client_id    = 739000000 + age*1000  # plausible synthetic

    x_in = np.array([[
        client_id, age, gender_val, dependents, edu_val,
        marital_val, income_val, card_val, months_book,
        rel_count, months_inactive, contacts,
        credit_limit, revolving_bal, open_to_buy,
        amt_chng, trans_amt, trans_ct, ct_chng, util_ratio,
        nb1_proxy, nb2_proxy,
    ]])

    pred_cls  = model.predict(x_in)[0]
    pred_prob = model.predict_proba(x_in)[0]
    pred_lbl  = CLASSES[pred_cls]
    conf      = pred_prob[pred_cls]
    is_attrited = (pred_cls == 0)

    st.markdown("---")
    res1, res2, res3 = st.columns([1.4, 1.4, 2])

    with res1:
        color_ = ACCENT2 if is_attrited else GREEN
        icon_  = "⚠️" if is_attrited else "✅"
        chip_  = "chip-red" if is_attrited else "chip-green"
        st.markdown(f"""
        <div class="pred-card">
          <div style="font-size:2.8rem">{icon_}</div>
          <div style="color:{MUTED};font-size:.78rem;letter-spacing:.06em;
                      text-transform:uppercase;margin-top:8px">Prediction</div>
          <div class="pred-label" style="color:{color_}">{pred_lbl}</div>
          <div style="margin-top:8px"><span class="{chip_}">{conf:.1%} confidence</span></div>
        </div>
        """, unsafe_allow_html=True)

    with res2:
        risk_pct = pred_prob[0] * 100
        bar_color = ACCENT2 if risk_pct > 50 else (GOLD if risk_pct > 25 else GREEN)
        st.markdown(f"""
        <div class="pred-card">
          <div style="font-size:2.8rem">📊</div>
          <div style="color:{MUTED};font-size:.78rem;letter-spacing:.06em;
                      text-transform:uppercase;margin-top:8px">Attrition Risk</div>
          <div class="pred-label" style="color:{bar_color}">{risk_pct:.1f}%</div>
          <div style="background:{BORDER};border-radius:999px;height:8px;margin-top:10px">
            <div style="background:{bar_color};border-radius:999px;
                        height:8px;width:{min(risk_pct,100):.0f}%"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with res3:
        sec("Class Probability Breakdown")
        fig, ax = plt.subplots(figsize=(5.5, 2.8))
        colors_ = [ACCENT2, GREEN]
        bars = ax.barh(CLASSES, pred_prob, color=colors_, height=0.45, zorder=3)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Probability")
        ax.grid(axis="x", zorder=0)
        for b, v in zip(bars, pred_prob):
            ax.text(v+.01, b.get_y()+b.get_height()/2,
                    f"{v:.4f}", va="center", fontsize=10,
                    fontweight="bold", color=TEXT)
        fig.tight_layout()
        fig_to_st(fig)

    # Insight tips
    if is_attrited:
        st.markdown(f"""
        <div style="background:{ACCENT2}15;border:1px solid {ACCENT2}44;
                    border-radius:12px;padding:16px 20px;margin-top:12px">
          <b style="color:{ACCENT2}">⚠️ Churn Risk Detected</b><br>
          <span style="color:{MUTED};font-size:.88rem">
          This customer profile matches patterns of attrited customers.
          Key risk signals: low transaction activity, high inactive months,
          elevated contact count. Consider proactive retention outreach.
          </span>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background:{GREEN}15;border:1px solid {GREEN}44;
                    border-radius:12px;padding:16px 20px;margin-top:12px">
          <b style="color:{GREEN}">✅ Likely to Stay</b><br>
          <span style="color:{MUTED};font-size:.88rem">
          This customer profile aligns with loyal, existing customers.
          High transaction count and revolving balance suggest healthy engagement.
          </span>
        </div>""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────
#  TAB 5 — DATA EXPLORER
# ────────────────────────────────────────────────────────
with t5:

    df_all = pd.DataFrame(X_all, columns=DISPLAY_NAMES)
    df_all["Label"] = [CLASSES[i] for i in y_all]

    sec("Dataset Summary")
    cc1,cc2,cc3,cc4 = st.columns(4)
    cc1.markdown(kpi(f"{len(df_all):,}", "Total Records",  "blue"), unsafe_allow_html=True)
    cc2.markdown(kpi(f"{len(DISPLAY_NAMES)}", "Features",  "green"), unsafe_allow_html=True)
    cc3.markdown(kpi(f"{np.sum(y_all==0):,}", "Attrited",  "red", f"{np.mean(y_all==0):.1%}"), unsafe_allow_html=True)
    cc4.markdown(kpi(f"{np.sum(y_all==1):,}", "Existing",  "green", f"{np.mean(y_all==1):.1%}"), unsafe_allow_html=True)

    sec("Numeric Feature Statistics")
    st.dataframe(
        df_all.drop("Label", axis=1).describe().round(3)
              .style.background_gradient(cmap="Blues"),
        use_container_width=True
    )

    sec("Feature Distribution — Select Feature")
    feat_choice = st.selectbox("", DISPLAY_NAMES[1:20], label_visibility="collapsed")
    fi_idx = DISPLAY_NAMES.index(feat_choice)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    # Histogram by class
    ax = axes[0]
    for ci, (cls, col_) in enumerate(zip(CLASSES, [ACCENT2, GREEN])):
        ax.hist(X_all[y_all==ci, fi_idx], bins=30, color=col_,
                alpha=.65, label=cls, density=True)
    ax.set_xlabel(feat_choice)
    ax.set_ylabel("Density")
    ax.set_title(f"{feat_choice} Distribution by Class", color=TEXT)
    ax.legend()
    ax.grid()

    # Box plot
    ax = axes[1]
    bp_data = [X_all[y_all==0, fi_idx], X_all[y_all==1, fi_idx]]
    bp = ax.boxplot(bp_data, patch_artist=True, notch=False,
                    medianprops={"color":GOLD,"linewidth":2})
    for patch, col_ in zip(bp["boxes"], [ACCENT2, GREEN]):
        patch.set_facecolor(col_+"44")
        patch.set_edgecolor(col_)
    ax.set_xticklabels(CLASSES)
    ax.set_title(f"{feat_choice} Box Plot", color=TEXT)
    ax.grid(axis="y")
    fig.tight_layout()
    fig_to_st(fig)

    sec("Correlation Heatmap (top 15 numeric features)")
    top_feats = DISPLAY_NAMES[1:16]
    corr = df_all[top_feats].corr()
    fig, ax = plt.subplots(figsize=(11, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=ax, cmap="coolwarm", center=0,
                annot=True, fmt=".2f", annot_kws={"size":7},
                linewidths=.4, linecolor=BG,
                cbar_kws={"shrink":.6})
    ax.set_title("Feature Correlation Matrix", color=TEXT, pad=10)
    fig.tight_layout()
    fig_to_st(fig)

    sec("Raw Data Sample (first 100 rows)")
    st.dataframe(df_all.head(100), use_container_width=True, height=320)

    csv_bytes = df_all.to_csv(index=False).encode()
    st.download_button(
        "⬇️  Download Full Dataset CSV",
        csv_bytes, "bank_churn_synthetic.csv", "text/csv",
        use_container_width=True
    )


# ════════════════════════════════════════════════════════
#  FOOTER
# ════════════════════════════════════════════════════════
st.markdown(f"""
<hr style="border-color:{BORDER};margin-top:40px"/>
<div style="text-align:center;color:{MUTED};font-size:.8rem;padding:10px 0 18px">
  🏦 Bank Customer Attrition Dashboard &nbsp;·&nbsp;
  Gaussian Naive Bayes &nbsp;·&nbsp;
  Built with Streamlit &amp; scikit-learn
</div>
""", unsafe_allow_html=True)