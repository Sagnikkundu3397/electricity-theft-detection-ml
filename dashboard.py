"""
⚡ Electricity Theft Detection — Interactive Dashboard
Dark-themed Streamlit app: input consumer profile → compare all models side by side.
Run with: streamlit run dashboard.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import os
import pickle

warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="⚡ Electricity Theft Detector",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS — dark navy theme ──────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
.stApp { background-color: #0e1117; color: #e0e0e0; }
/* Sidebar */
section[data-testid="stSidebar"] { background-color: #161b22; }
/* Headers */
h1, h2, h3 { color: #58a6ff !important; }
/* Cards */
.card {
    background: #161b22;
    border-radius: 12px;
    padding: 18px 24px;
    margin: 8px 0;
    border-left: 4px solid #58a6ff;
}
.card-theft { border-left: 4px solid #f85149; }
.card-normal { border-left: 4px solid #3fb950; }
/* Metric label */
.metric-label { font-size: 13px; color: #8b949e; margin-bottom: 2px; }
.metric-value { font-size: 22px; font-weight: 700; }
.theft-text  { color: #f85149; }
.normal-text { color: #3fb950; }
/* Buttons */
div.stButton > button {
    background: linear-gradient(135deg, #1f6feb, #388bfd);
    color: white; border-radius: 8px; border: none;
    padding: 10px 24px; font-weight: 600; width: 100%;
    transition: transform 0.2s;
}
div.stButton > button:hover { transform: translateY(-2px); }
/* Slider */
.stSlider .st-bo { background: #58a6ff; }
/* Table */
.stDataFrame { background: #161b22; }
</style>
""", unsafe_allow_html=True)


# ── Load / train models ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training all models… (first run only)")
def get_models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    DATA_PATH = os.path.join('data', 'raw', 'electricity_theft_data.csv')
    if not os.path.exists(DATA_PATH):
        DATA_PATH = os.path.join('..', 'data', 'raw', 'electricity_theft_data.csv')

    df = pd.read_csv(DATA_PATH)
    cols = [c for c in df.columns if c not in ['CONS_NO', 'FLAG']]
    df_num = df[cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    feat = pd.DataFrame({
        'average_consumption': df_num.mean(axis=1),
        'std_consumption':     df_num.std(axis=1),
        'max_consumption':     df_num.max(axis=1),
        'min_consumption':     df_num.min(axis=1),
    })
    X = feat.values
    y = df['FLAG'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    trained = {}

    base_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, class_weight='balanced', n_jobs=-1, random_state=42),
        'AdaBoost':            AdaBoostClassifier(n_estimators=100, random_state=42),
        'KNN':                 KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }
    for name, mdl in base_models.items():
        mdl.fit(X_tr_s, y_train)
        trained[name] = {'model': mdl, 'scaled': True}

    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(n_estimators=100, use_label_encoder=False,
                            eval_metric='logloss', random_state=42, n_jobs=-1)
        xgb.fit(X_tr_s, y_train)
        trained['XGBoost'] = {'model': xgb, 'scaled': True}
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier
        cat = CatBoostClassifier(iterations=200, depth=6, verbose=0, random_seed=42)
        cat.fit(X_train, y_train)
        trained['CatBoost'] = {'model': cat, 'scaled': False}
    except ImportError:
        pass

    return trained, scaler, X_test, X_te_s, y_test


models_dict, scaler, X_test_raw, X_test_scaled, y_test = get_models()

# ── Sidebar — Consumer Profile Input ─────────────────────────────────────────
st.sidebar.markdown("## ⚡ Consumer Profile")
st.sidebar.markdown("---")
st.sidebar.markdown("**Adjust the consumption features:**")

avg_c = st.sidebar.slider("📊 Average Daily Consumption (kWh)", 0.0, 50.0, 5.0, 0.1)
std_c = st.sidebar.slider("📉 Std Dev of Consumption (kWh)",     0.0, 30.0, 3.0, 0.1)
max_c = st.sidebar.slider("📈 Max Consumption (kWh)",            0.0, 100.0, 15.0, 0.5)
min_c = st.sidebar.slider("📉 Min Consumption (kWh)",            0.0, 10.0,  0.5, 0.1)

st.sidebar.markdown("---")
selected_model = st.sidebar.selectbox("🤖 Primary Model", list(models_dict.keys()))
col_btn1, col_btn2 = st.sidebar.columns(2)
predict_btn  = col_btn1.button("🔍 Predict")
compare_btn  = col_btn2.button("📊 Compare All")

# ── Main Title ────────────────────────────────────────────────────────────────
st.markdown("# ⚡ Electricity Theft Detection Dashboard")
st.markdown("*AI-powered detection of non-technical losses using smart meter data*")
st.markdown("---")

# ── Prediction Logic ──────────────────────────────────────────────────────────
input_vec = np.array([[avg_c, std_c, max_c, min_c]])
input_scaled = scaler.transform(input_vec)

def predict_one(name, entry):
    mdl  = entry['model']
    vec  = input_scaled if entry['scaled'] else input_vec
    pred = int(mdl.predict(vec)[0])
    prob = float(mdl.predict_proba(vec)[0][1])
    return pred, prob

# ── Always show comparison panel ─────────────────────────────────────────────
col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("### 🧪 Consumer Input Summary")
    st.markdown(f"""
    <div class='card'>
    <div class='metric-label'>Average Daily Consumption</div>
    <div class='metric-value'>{avg_c:.2f} kWh</div>
    </div>
    <div class='card'>
    <div class='metric-label'>Std Dev (Volatility)</div>
    <div class='metric-value'>{std_c:.2f} kWh</div>
    </div>
    <div class='card'>
    <div class='metric-label'>Max Consumption</div>
    <div class='metric-value'>{max_c:.2f} kWh</div>
    </div>
    <div class='card'>
    <div class='metric-label'>Min Consumption</div>
    <div class='metric-value'>{min_c:.2f} kWh</div>
    </div>
    """, unsafe_allow_html=True)

with col_right:
    st.markdown("### 🤖 Model Comparison Results")

    all_results = {}
    for name, entry in models_dict.items():
        p, prob = predict_one(name, entry)
        all_results[name] = {'pred': p, 'prob': prob}

    rows_html = ""
    for name, r in all_results.items():
        label     = "⚠️ THEFT" if r['pred'] == 1 else "✅ Normal"
        pct       = r['prob'] * 100
        cls       = "theft-text" if r['pred'] == 1 else "normal-text"
        bar_color = "#f85149"   if r['pred'] == 1 else "#3fb950"
        icon = "🔴" if r['pred'] == 1 else "🟢"
        rows_html += f"""
        <div style='display:flex; justify-content:space-between; align-items:center;
                    background:#161b22; border-radius:8px; padding:10px 16px; margin:6px 0;'>
          <span style='font-size:15px; font-weight:600'>{name}</span>
          <span class='{cls}' style='font-size:15px; font-weight:700'>{icon} {label}</span>
          <div style='width:120px; background:#21262d; border-radius:4px; height:12px;'>
            <div style='width:{pct:.0f}%; background:{bar_color}; border-radius:4px; height:12px;'></div>
          </div>
          <span style='font-size:13px; color:#8b949e; min-width:55px; text-align:right'>{pct:.1f}% theft</span>
        </div>
        """
    st.markdown(rows_html, unsafe_allow_html=True)

# ── Primary model big result ─────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"### 🔬 Primary Prediction — {selected_model}")

p_sel, prob_sel = predict_one(selected_model, models_dict[selected_model])
is_theft = p_sel == 1
verdict_color = "#f85149" if is_theft else "#3fb950"
verdict_icon  = "⚠️"      if is_theft else "✅"
verdict_label = "ELECTRICITY THEFT DETECTED" if is_theft else "NORMAL USAGE PATTERN"

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""
    <div class='card {"card-theft" if is_theft else "card-normal"}'>
      <div class='metric-label'>Verdict</div>
      <div class='metric-value' style='color:{verdict_color}; font-size:18px'>{verdict_icon} {verdict_label}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.metric("Theft Probability", f"{prob_sel*100:.1f}%")
with c3:
    st.metric("Normal Probability", f"{(1-prob_sel)*100:.1f}%")

# ── Model performance summary table ─────────────────────────────────────────
st.markdown("---")
st.markdown("### 📋 Model Performance on Full Test Set")

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score, precision_score

@st.cache_data(show_spinner=False)
def compute_test_metrics(_models_dict, _X_test_raw, _X_test_scaled, _y_test):
    rows = []
    for name, entry in _models_dict.items():
        mdl  = entry['model']
        Xte  = _X_test_scaled if entry['scaled'] else _X_test_raw
        yp   = mdl.predict(Xte)
        ypr  = mdl.predict_proba(Xte)[:, 1]
        rows.append({
            'Model':     name,
            'Accuracy':  round(accuracy_score(_y_test, yp),  4),
            'F1-Score':  round(f1_score(_y_test, yp),        4),
            'Recall':    round(recall_score(_y_test, yp),    4),
            'Precision': round(precision_score(_y_test, yp), 4),
            'ROC-AUC':   round(roc_auc_score(_y_test, ypr),  4),
        })
    return pd.DataFrame(rows).set_index('Model').sort_values('ROC-AUC', ascending=False)

df_metrics = compute_test_metrics(models_dict, X_test_raw, X_test_scaled, y_test)
st.dataframe(
    df_metrics.style
        .highlight_max(color='#1a3a1a')
        .highlight_min(color='#3a1a1a')
        .format("{:.4f}"),
    use_container_width=True
)

# ── ROC chart ────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📈 ROC Curves — All Models")

from sklearn.metrics import roc_curve

fig, ax = plt.subplots(figsize=(9, 6))
fig.patch.set_facecolor('#0e1117')
ax.set_facecolor('#0e1117')
ls_cycle = ['-', '--', '-.', ':', (0,(5,1)), (0,(3,1,1,1)), (0,(1,1))]
colors_r = sns.color_palette("tab10", len(models_dict))

for (name, entry), ls, clr in zip(models_dict.items(), ls_cycle, colors_r):
    Xte = X_test_scaled if entry['scaled'] else X_test_raw
    ypr = entry['model'].predict_proba(Xte)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, ypr)
    auc = roc_auc_score(y_test, ypr)
    ax.plot(fpr, tpr, lw=2, ls=ls, color=clr, label=f"{name} (AUC={auc:.3f})")

ax.plot([0,1],[0,1],'--', color='gray', lw=1)
ax.set_xlabel('False Positive Rate', color='#8b949e')
ax.set_ylabel('True Positive Rate', color='#8b949e')
ax.set_title('ROC Curves — All Models', color='#58a6ff', fontsize=13)
ax.tick_params(colors='#8b949e')
ax.spines[:].set_color('#21262d')
ax.legend(fontsize=8, facecolor='#161b22', edgecolor='#30363d', labelcolor='#e0e0e0')
ax.grid(alpha=0.15, color='#30363d')
plt.tight_layout()
st.pyplot(fig)
plt.close()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#8b949e; font-size:12px'>"
    "⚡ Electricity Theft Detection System &nbsp;|&nbsp; "
    "SGCC Dataset &nbsp;|&nbsp; Built with Streamlit + Scikit-Learn + CatBoost"
    "</div>",
    unsafe_allow_html=True
)
