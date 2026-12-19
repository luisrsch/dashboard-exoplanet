import os
import glob
import joblib
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, accuracy_score,
    precision_score, recall_score, brier_score_loss, roc_curve,
    precision_recall_curve, confusion_matrix
)
from sklearn.calibration import calibration_curve

# Configuração da página
st.set_page_config(
    page_title="Kepler KOI — Classificador de Exoplanetas",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo global
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.65rem;
    }
    h1.main-dash-title {
        font-size: 2.00rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
    }
    .main-dash-subtitle {
        font-size: 0.88rem;
        opacity: 0.78;
        margin: 0 0 0.35rem 0;
    }
    hr.tabs-sep {
        margin: 0.35rem 0 0.55rem 0;
        border: none;
        border-top: 1px solid rgba(128, 128, 128, 0.28);
    }
    h3.tab-section-title {
        font-size: 1.35rem;
        font-weight: 600;
        margin: 0 0 0.55rem 0;
        line-height: 1.3;
    }
    </style>
    """,
    unsafe_allow_html=True
)

def kepler_mutual_info(X, y):
    return mutual_info_classif(X, y, random_state=SEED)

# Formatação e validação padrão brasileiro (vírgula decimal)
def fmt_br(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def fmt_br_adaptive(val: float) -> str:
    if val != 0 and abs(val) < 0.05:
        s = f"{val:.4f}".rstrip("0").rstrip(".")
        if "." not in s:
            s += ".00"
        elif len(s.split(".")[1]) == 1:
            s += "0"
        return s.replace(".", ",")
    return f"{val:.2f}".replace(".", ",")


def parse_br_float(raw_str: str, lo: float, hi: float):
    if raw_str is None:
        return None, "Campo vazio."
    cleaned = raw_str.strip().replace(" ", "").replace(",", ".")
    if not cleaned:
        return None, "Campo vazio."
    try:
        val = float(cleaned)
    except ValueError:
        return None, f"Use apenas números ({fmt_br(lo, 2)} a {fmt_br(hi, 2)})."
    if not np.isfinite(val):
        return None, "Número inválido."
    if val < lo or val > hi:
        return None, f"Fora da faixa ({fmt_br(lo, 2)} a {fmt_br(hi, 2)})."
    return val, None


# Constantes e definições do modelo
SEED = 42
THRESHOLD = 0.50
BUNDLE_FILENAMES = ["kepler_bundle.joblib", "data/kepler_bundle.joblib"]

FEATURES_16 = [
    "koi_prad", "koi_period", "koi_model_snr", "koi_depth",
    "koi_teq", "koi_impact", "koi_insol", "koi_duration",
    "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",
    "ra", "dec", "koi_time0bk", "koi_eccen"
]

FEATURE_LABELS = {
    "koi_prad": ("Raio Planetário (R⊕) ★ Top 1", 0.01, 2000.0, 2.26, "Raio estimado em múltiplos do raio terrestre"),
    "koi_period": ("Período Orbital (dias) ★ Top 2", 0.05, 5000.0, 9.48, "Período entre trânsitos consecutivos"),
    "koi_model_snr": ("Relação Sinal-Ruído (SNR) ★ Top 3", 0.0, 20000.0, 35.8, "Significância estatística do sinal ajustado"),
    "koi_depth": ("Profundidade do Trânsito (ppm) ★ Top 4", 0.1, 1000000.0, 615.0, "Queda relativa de fluxo estelar"),
    "koi_teq": ("Temperatura de Equilíbrio (K)", 10.0, 15000.0, 793.0, "Temperatura planetária estimada"),
    "koi_impact": ("Parâmetro de Impacto", 0.0, 10.0, 0.39, "Distância projetada ao centro do disco estelar"),
    "koi_insol": ("Fluxo de Insolação (S⊕)", 0.001, 500000.0, 93.6, "Radiação recebida relativa à Terra"),
    "koi_duration": ("Duração do Trânsito (horas)", 0.05, 100.0, 2.95, "Duração total do trânsito fotométrico"),
    "koi_steff": ("Temperatura Efetiva Estelar (K)", 2000.0, 20000.0, 5455.0, "Temperatura da estrela hospedeira"),
    "koi_slogg": ("Gravidade Superficial Estelar (log g)", 0.5, 6.0, 4.44, "Logaritmo da gravidade superficial"),
    "koi_srad": ("Raio Estelar (R☉)", 0.05, 200.0, 0.99, "Raio da estrela em múltiplos do raio solar"),
    "koi_kepmag": ("Magnitude Kepler (Kp)", 5.0, 22.0, 14.2, "Brilho aparente na banda fotométrica Kepler"),
    "ra": ("Ascensão Reta (graus)", 275.0, 305.0, 291.5, "Coordenada equatorial celeste (RA)"),
    "dec": ("Declinação (graus)", 35.0, 55.0, 44.1, "Coordenada equatorial celeste (Dec)"),
    "koi_time0bk": ("Época de Trânsito (BKJD)", 100.0, 300.0, 137.2, "Tempo central do primeiro trânsito observado"),
    "koi_eccen": ("Excentricidade Orbital", 0.0, 0.99, 0.0, "Excentricidade da órbita ajustada")
}


def short_feature_name(feat_key: str) -> str:
    raw_label = FEATURE_LABELS.get(feat_key, (feat_key,))[0]
    return raw_label.split(" ★")[0].strip()


def format_row_inputs(raw_row_dict, feats_order, medians_dict):
    prepared = {}
    for feat in feats_order:
        if feat in FEATURE_LABELS:
            _, lo, hi, fallback_med, _ = FEATURE_LABELS[feat]
            t_med = medians_dict.get(feat, fallback_med)
            if pd.isna(t_med):
                t_med = fallback_med
            val = raw_row_dict.get(feat, t_med)
            if pd.isna(val):
                val = t_med
            val_clipped = float(np.clip(val, lo, hi))
            txt = fmt_br_adaptive(val_clipped)
            parsed, _ = parse_br_float(txt, float(lo), float(hi))
            prepared[feat] = parsed if parsed is not None else val_clipped
        else:
            t_med = medians_dict.get(feat, 0.0)
            if pd.isna(t_med):
                t_med = 0.0
            val = raw_row_dict.get(feat, t_med)
            if pd.isna(val):
                val = t_med
            prepared[feat] = float(val) if isinstance(val, (int, float, np.number)) else val
    return prepared


def get_counterfactuals(model, base_row_dict, feats_order, thr=THRESHOLD, max_suggestions=2):
    # Busca até 2 atributos individuais que invertem a decisão atual do modelo
    base_df = pd.DataFrame([base_row_dict])[feats_order]
    base_prob = float(model.predict_proba(base_df)[0, 1])
    base_cls = int(base_prob >= thr)

    priority = [
        "koi_prad", "koi_model_snr", "koi_depth", "koi_period",
        "koi_teq", "koi_impact", "koi_insol", "koi_duration",
        "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag",
        "ra", "dec", "koi_time0bk", "koi_eccen"
    ]
    candidates = [f for f in priority if f in feats_order]
    suggestions = []
    best_impacts = []

    for feat in candidates:
        _, lo, hi, med, _ = FEATURE_LABELS.get(feat, (feat, 0.0, 1000.0, 1.0, ""))
        cur_val = float(base_row_dict[feat])

        lin_grid = np.linspace(lo, hi, num=80)
        if lo > 0:
            geom_grid = np.geomspace(lo, hi, num=80)
            grid = np.unique(np.concatenate([lin_grid, geom_grid, [lo, med, hi]]))
        else:
            geom_grid = np.geomspace(1e-3, hi, num=70)
            grid = np.unique(np.concatenate([lin_grid, geom_grid, [lo, med, hi]]))

        grid = sorted(grid, key=lambda v: abs(float(v) - cur_val))

        trial_rows = []
        trial_vals = []
        for val in grid:
            val_f = float(round(val, 2))
            if np.isclose(val_f, cur_val, rtol=1e-4, atol=1e-3):
                continue
            trial = dict(base_row_dict)
            trial[feat] = val_f
            trial_rows.append(trial)
            trial_vals.append(val_f)

        if not trial_rows:
            continue

        trials_df = pd.DataFrame(trial_rows)[feats_order]
        probs = model.predict_proba(trials_df)[:, 1]

        flipped_indices = np.where((probs >= thr).astype(int) != base_cls)[0]
        if len(flipped_indices) > 0:
            first_idx = int(flipped_indices[0])
            suggestions.append((
                short_feature_name(feat),
                cur_val,
                trial_vals[first_idx],
                float(probs[first_idx]),
                True
            ))
            if len(suggestions) >= max_suggestions:
                break
        else:
            if base_cls == 0:
                best_i = int(np.argmax(probs))
                gain = float(probs[best_i]) - base_prob
            else:
                best_i = int(np.argmin(probs))
                gain = base_prob - float(probs[best_i])
            best_impacts.append((
                gain,
                short_feature_name(feat),
                cur_val,
                trial_vals[best_i],
                float(probs[best_i]),
                False
            ))

    if len(suggestions) < max_suggestions and best_impacts:
        best_impacts.sort(key=lambda x: x[0], reverse=True)
        already = {s[0] for s in suggestions}
        for _, name, cur_v, new_v, new_p, flipped in best_impacts:
            if name not in already:
                suggestions.append((name, cur_v, new_v, new_p, flipped))
                already.add(name)
                if len(suggestions) >= max_suggestions:
                    break

    return suggestions


TEST_METRICS_TABLE = pd.DataFrame([
    {"Modelo": "Gradient Boosting (Otimizado)", "Acurácia": 0.9361, "Precisão": 0.9066, "Recall": 0.9182, "F1-Score": 0.9124, "AUC-ROC": 0.9824, "PR-AUC": 0.9662, "Brier Score": 0.0527},
    {"Modelo": "Gradient Boosting",             "Acurácia": 0.9137, "Precisão": 0.8761, "Recall": 0.8873, "F1-Score": 0.8817, "AUC-ROC": 0.9684, "PR-AUC": 0.9387, "Brier Score": 0.0655},
    {"Modelo": "Random Forest",                 "Acurácia": 0.9150, "Precisão": 0.8891, "Recall": 0.8745, "F1-Score": 0.8818, "AUC-ROC": 0.9680, "PR-AUC": 0.9369, "Brier Score": 0.0658},
    {"Modelo": "AdaBoost",                      "Acurácia": 0.8880, "Precisão": 0.8299, "Recall": 0.8691, "F1-Score": 0.8490, "AUC-ROC": 0.9523, "PR-AUC": 0.9093, "Brier Score": 0.1880},
    {"Modelo": "Decision Tree",                 "Acurácia": 0.8748, "Precisão": 0.7857, "Recall": 0.9000, "F1-Score": 0.8390, "AUC-ROC": 0.9284, "PR-AUC": 0.8279, "Brier Score": 0.0947},
    {"Modelo": "SVM",                           "Acurácia": 0.8353, "Precisão": 0.7492, "Recall": 0.8200, "F1-Score": 0.7830, "AUC-ROC": 0.9096, "PR-AUC": 0.8310, "Brier Score": 0.1170},
    {"Modelo": "Logistic Regression",           "Acurácia": 0.8300, "Precisão": 0.7526, "Recall": 0.7909, "F1-Score": 0.7713, "AUC-ROC": 0.8995, "PR-AUC": 0.8016, "Brier Score": 0.1228},
    {"Modelo": "KNN",                           "Acurácia": 0.8215, "Precisão": 0.7306, "Recall": 0.8036, "F1-Score": 0.7654, "AUC-ROC": 0.8870, "PR-AUC": 0.7614, "Brier Score": 0.1301},
    {"Modelo": "Naive Bayes",                   "Acurácia": 0.6930, "Precisão": 0.5432, "Recall": 0.9600, "F1-Score": 0.6938, "AUC-ROC": 0.8730, "PR-AUC": 0.7285, "Brier Score": 0.3003},
])

IMPORTANCE_TABLE = pd.DataFrame([
    {"Atributo": "koi_prad",      "Descrição": "Raio Planetário",          "Mutual Information": 0.2081, "Gini MDI (RF)": 0.1606},
    {"Atributo": "koi_period",    "Descrição": "Período Orbital",          "Mutual Information": 0.1387, "Gini MDI (RF)": 0.0943},
    {"Atributo": "koi_model_snr", "Descrição": "Relação Sinal-Ruído",      "Mutual Information": 0.1285, "Gini MDI (RF)": 0.1375},
    {"Atributo": "koi_depth",     "Descrição": "Profundidade do Trânsito", "Mutual Information": 0.1198, "Gini MDI (RF)": 0.0780},
    {"Atributo": "koi_teq",       "Descrição": "Temperatura de Equilíbrio","Mutual Information": 0.1186, "Gini MDI (RF)": 0.0710},
    {"Atributo": "koi_impact",    "Descrição": "Parâmetro de Impacto",     "Mutual Information": 0.0890, "Gini MDI (RF)": 0.0847},
    {"Atributo": "koi_insol",     "Descrição": "Fluxo de Insolação",       "Mutual Information": 0.0950, "Gini MDI (RF)": 0.0840},
])


# Carregamento do modelo serializado (com fallback caso o .joblib não esteja presente)
@st.cache_resource(show_spinner="Carregando modelo serializado Kepler KOI...")
def load_pipeline():
    for bundle_path in BUNDLE_FILENAMES:
        if os.path.exists(bundle_path):
            bundle = joblib.load(bundle_path)
            return (
                bundle["models"],
                bundle["n_train"],
                bundle["X_test"],
                bundle["y_test"],
                bundle["active_features"],
                bundle.get("source_label", f"Modelo Serializado ({os.path.basename(bundle_path)})"),
                bundle["train_medians"],
            )

    # Fallback: leitura do CSV local ou geração de demonstração se o arquivo .joblib não existir
    df = None
    source_tag = "Catálogo NASA Kepler KOI (Fallback sem .joblib)"

    local_csvs = glob.glob("*.csv") + glob.glob("data/*.csv")
    for candidate_path in local_csvs:
        try:
            temp_df = pd.read_csv(candidate_path, comment="#", nrows=5)
            if "koi_disposition" in temp_df.columns:
                df = pd.read_csv(candidate_path, comment="#")
                source_tag = f"Catálogo NASA Kepler KOI ({os.path.basename(candidate_path)})"
                break
        except (pd.errors.ParserError, UnicodeDecodeError, OSError):
            continue

    if df is not None and "koi_disposition" in df.columns:
        df_clean = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
        y = (df_clean["koi_disposition"] == "CONFIRMED").astype(int)
        available_feats = [c for c in FEATURES_16 if c in df_clean.columns]
        if len(available_feats) < 10:
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
            leak_prefixes = ("koi_score", "koi_fpflag", "kepid", "rowid")
            available_feats = [
                c for c in numeric_cols
                if not c.startswith(leak_prefixes) and not c.endswith(("_err1", "_err2"))
            ][:16]
        X = df_clean[available_feats].copy()
    else:
        source_tag = "Dados Sintéticos de Demonstração (adicione kepler_bundle.joblib na pasta do projeto)"
        rng = np.random.default_rng(SEED)
        n_samples = 7587
        y = pd.Series(rng.binomial(1, 0.3622, size=n_samples), name="target")
        available_feats = FEATURES_16
        synth = {}
        for feat in available_feats:
            _, lo, hi, med, _ = FEATURE_LABELS[feat]
            pos_shift = 0.75 if feat in ("koi_prad", "koi_depth", "koi_impact") else 1.25
            vals = np.where(
                y == 1,
                rng.normal(med * pos_shift, max(abs(med) * 0.25, 0.05), n_samples),
                rng.normal(med * (2.0 - pos_shift), max(abs(med) * 0.45, 0.08), n_samples)
            )
            synth[feat] = np.clip(vals, lo, hi)
        X = pd.DataFrame(synth)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    k_best = min(16, X_train.shape[1])
    pipe_gb_opt = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=mutual_info_classif, k=k_best)),
        ("clf", GradientBoostingClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.2,
            min_samples_leaf=5,
            subsample=1.0,
            random_state=SEED
        ))
    ])
    pipe_gb_opt.fit(X_train, y_train)

    pipe_gb_base = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=mutual_info_classif, k=min(12, X_train.shape[1]))),
        ("clf", GradientBoostingClassifier(random_state=SEED))
    ])
    pipe_gb_base.fit(X_train, y_train)

    pipe_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=mutual_info_classif, k=min(12, X_train.shape[1]))),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))
    ])
    pipe_rf.fit(X_train, y_train)

    models = {
        "Gradient Boosting (Otimizado)": pipe_gb_opt,
        "Gradient Boosting (Padrão)": pipe_gb_base,
        "Random Forest (Padrão)": pipe_rf
    }
    train_medians = X_train.median().to_dict()
    return models, len(X_train), X_test, y_test, available_feats, source_tag, train_medians


models, n_train_samples, X_test, y_test, active_features, source_label, train_medians = load_pipeline()
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

fitted_models = {}
for m_name, m_obj in models.items():
    try:
        check_is_fitted(m_obj)
        fitted_models[m_name] = m_obj
    except NotFittedError:
        pass
models = fitted_models
winner_model = models["Gradient Boosting (Otimizado)"]

raw_active_features = list(active_features)
ui_features = [f for f in FEATURES_16 if f in raw_active_features]
if len(ui_features) == 0:
    ui_features = list(FEATURES_16)

# Cabeçalho e navegação
st.markdown('<h1 class="main-dash-title">Classificação de Candidatos a Exoplanetas (Catálogo NASA Kepler)</h1>', unsafe_allow_html=True)
st.markdown(
    f'<div class="main-dash-subtitle">Fonte ativa: {source_label} | Divisão estratificada: {n_train_samples} treino / {len(X_test)} teste (SEED={SEED})</div>',
    unsafe_allow_html=True
)
st.markdown('<div id="tabs-anchor" style="height: 1px;"></div>', unsafe_allow_html=True)

TABS = [
    "Visão Geral e Atributos",
    "Avaliação e Calibração",
    "Simulador Interativo",
    "Model Card"
]

active_tab = st.radio(
    "Navegação",
    TABS,
    horizontal=True,
    label_visibility="collapsed",
    key="main_nav_tab"
)
st.markdown('<hr class="tabs-sep">', unsafe_allow_html=True)

# Barra lateral
with st.sidebar:
    st.title("🪐 Kepler KOI Classifier")
    st.caption("Classificação Astrofísica de Exoplanetas via Gradient Boosting")
    st.divider()

    st.markdown("**Resumo do Modelo Vencedor**")
    st.markdown("- **Algoritmo:** `GradientBoostingClassifier`")
    st.markdown("- **Atributos:** `k = 16` (Informação Mútua)")
    st.markdown("- **Limiar de Decisão:** `0,50` (50%)")
    st.markdown("- **AUC-ROC Teste:** `0,9824`")
    st.markdown("- **PR-AUC Teste:** `0,9662`")
    st.markdown("- **F1-Score Teste:** `0,9124`")
    st.markdown("- **Brier Score:** `0,0527`")

# Rolagem automática na troca de abas
prev_tab = st.session_state.get("_prev_nav_tab", None)
if prev_tab != active_tab:
    st.session_state["_prev_nav_tab"] = active_tab
    nav_seq = st.session_state.get("_nav_seq", 0) + 1
    st.session_state["_nav_seq"] = nav_seq

    if active_tab != "Visão Geral e Atributos":
        components.html(
            f"""
            <script>
            // seq={nav_seq}
            setTimeout(() => {{
                const doc = window.parent.document;
                const anchor = doc.getElementById('tabs-anchor');
                if (!anchor) return;
                const header = doc.querySelector('header[data-testid="stHeader"]') || doc.querySelector('header');
                const headerH = header ? header.getBoundingClientRect().height : 56;
                const delta = anchor.getBoundingClientRect().top - headerH - 8;
                const targets = [
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('section.main'),
                    doc.documentElement,
                    doc.body
                ].filter(Boolean);
                targets.forEach(el => {{
                    if (el.scrollHeight > el.clientHeight) {{
                        el.scrollTo({{ top: Math.max(0, el.scrollTop + delta), behavior: 'smooth' }});
                    }}
                }});
                window.parent.scrollBy({{ top: delta, behavior: 'smooth' }});
            }}, 90);
            </script>
            """,
            height=0
        )
    elif prev_tab is not None:
        components.html(
            f"""
            <script>
            // seq={nav_seq}
            setTimeout(() => {{
                const doc = window.parent.document;
                const targets = [
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('section.main'),
                    doc.documentElement,
                    doc.body
                ].filter(Boolean);
                targets.forEach(el => {{
                    el.scrollTop = 0;
                    if (typeof el.scrollTo === 'function') {{
                        el.scrollTo({{ top: 0, behavior: 'smooth' }});
                    }}
                }});
                window.parent.scrollTo({{ top: 0, behavior: 'smooth' }});
            }}, 90);
            </script>
            """,
            height=0
        )

# Aba 1: Visão Geral e Atributos
if active_tab == "Visão Geral e Atributos":
    st.markdown('<h3 class="tab-section-title">Desempenho Consolidado e Importância dos Atributos</h3>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AUC-ROC (Teste)", "0,9824", "+0,0140 vs. Padrão")
    c2.metric("PR-AUC (Teste)", "0,9662", "+0,0275 vs. Padrão")
    c3.metric("F1-Score (Teste)", "0,9124", "+0,0307 vs. Padrão")
    c4.metric("Brier Score (Calibração)", "0,0527", "-0,0128 vs. Padrão")

    st.subheader("Comparação Completa no Conjunto de Teste Independente (N = 1.518)")
    st.dataframe(
        TEST_METRICS_TABLE.style.highlight_max(
            subset=["Acurácia", "Precisão", "Recall", "F1-Score", "AUC-ROC", "PR-AUC"],
            color="#d4edda"
        ).highlight_min(
            subset=["Brier Score"],
            color="#d4edda"
        ).format(lambda v: fmt_br(v, 4) if isinstance(v, (int, float)) else v),
        use_container_width=True,
        hide_index=True
    )

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.subheader("Importância dos Principais Atributos (MI vs. Gini MDI)")
        imp_melted = IMPORTANCE_TABLE.melt(
            id_vars=["Atributo", "Descrição"],
            value_vars=["Mutual Information", "Gini MDI (RF)"],
            var_name="Critério",
            value_name="Importância"
        )
        fig_imp = px.bar(
            imp_melted,
            x="Importância",
            y="Atributo",
            color="Critério",
            barmode="group",
            orientation="h",
            hover_data=["Descrição"],
            color_discrete_sequence=["#1f77b4", "#ff7f0e"]
        )
        fig_imp.update_layout(
            yaxis={"categoryorder": "total ascending"},
            separators=",.",
            height=380,
            margin=dict(l=10, r=10, t=20, b=10)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_right:
        st.subheader("Validação Estatística e Decisões Metodológicas")
        st.markdown("""
        - **Prevenção de Data Leakage:** Remoção de `koi_score`, `koi_fpflag_*` e incertezas antes do split 80/20 estratificado. Imputação, escalonamento e seleção encapsulados em `Pipeline`.
        - **Validação Cruzada (Seção 3):** Os 8 modelos base foram comparados via validação cruzada estratificada de 5 *folds* no treino (`N_FEATURES = 12`).
        - **Teste de Friedman:** `χ² = 34,6000` (`p = 0,000013`) confirmou diferenças significativas entre os 8 algoritmos avaliados.
        - **Teste de Wilcoxon:** `W = 6,0000` (`p = 0,8125`) indicou empate estatístico entre Gradient Boosting e Random Forest na configuração padrão.
        - **Escolha do Modelo:** O Gradient Boosting seguiu para o ajuste fino por apresentar menor variação entre folds (`±0,0031`) e menor diferença treino-validação (`0,0142`), alcançando **`0,9784 ± 0,0020`** de AUC-ROC na validação cruzada.
        """)

# Aba 2: Avaliação e Calibração
elif active_tab == "Avaliação e Calibração":
    st.markdown(
        f'<h3 class="tab-section-title">Análise Operacional no Conjunto de Teste (Limiar = {fmt_br(THRESHOLD, 2)})</h3>',
        unsafe_allow_html=True
    )

    y_probs_opt = winner_model.predict_proba(X_test)[:, 1]
    y_pred_thr = (y_probs_opt >= THRESHOLD).astype(int)

    acc_cur = accuracy_score(y_test, y_pred_thr)
    prec_cur = precision_score(y_test, y_pred_thr, zero_division=0)
    rec_cur = recall_score(y_test, y_pred_thr, zero_division=0)
    f1_cur = f1_score(y_test, y_pred_thr, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thr).ravel()
    fpr_cur = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr_cur = rec_cur

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Acurácia", fmt_br(acc_cur, 4))
    m2.metric("Precisão", fmt_br(prec_cur, 4))
    m3.metric("Sensibilidade / Recall", fmt_br(rec_cur, 4))
    m4.metric("F1-Score", fmt_br(f1_cur, 4))

    legend_cfg = dict(
        orientation="h",
        yanchor="top",
        y=-0.20,
        xanchor="center",
        x=0.5,
        font=dict(size=11)
    )
    margin_cfg = dict(l=50, r=20, t=55, b=115)

    c_roc, c_pr = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        for name, mdl in models.items():
            probs = mdl.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, probs)
            auc_val = roc_auc_score(y_test, probs)
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} ({fmt_br(auc_val, 4)})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Aleatório", line=dict(dash="dash", color="gray")))
        fig_roc.add_trace(go.Scatter(
            x=[fpr_cur], y=[tpr_cur],
            mode="markers",
            name=f"Ponto Operacional (Limiar={fmt_br(THRESHOLD, 2)})",
            marker=dict(color="red", size=12, symbol="diamond", line=dict(width=1.5, color="black"))
        ))
        fig_roc.update_layout(
            title=dict(text="Curva ROC", x=0.0, xanchor="left"),
            xaxis=dict(title="Taxa de Falsos Positivos (FPR)", range=[0, 1]),
            yaxis=dict(title="Taxa de Verdadeiros Positivos (TPR)", range=[0, 1]),
            separators=",.",
            height=460,
            margin=margin_cfg,
            legend=legend_cfg
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_pr:
        fig_pr = go.Figure()
        for name, mdl in models.items():
            probs = mdl.predict_proba(X_test)[:, 1]
            prec, rec, _ = precision_recall_curve(y_test, probs)
            ap_val = average_precision_score(y_test, probs)
            fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{name} ({fmt_br(ap_val, 4)})"))
        fig_pr.add_trace(go.Scatter(
            x=[rec_cur], y=[prec_cur],
            mode="markers",
            name=f"Ponto Operacional (Limiar={fmt_br(THRESHOLD, 2)})",
            marker=dict(color="red", size=12, symbol="diamond", line=dict(width=1.5, color="black"))
        ))
        fig_pr.update_layout(
            title=dict(text="Curva Precision-Recall", x=0.0, xanchor="left"),
            xaxis=dict(title="Sensibilidade (Recall)", range=[0, 1]),
            yaxis=dict(title="Precisão (Precision)", range=[0, 1]),
            separators=",.",
            height=460,
            margin=margin_cfg,
            legend=legend_cfg
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    c_cal, c_cm = st.columns(2)
    with c_cal:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfeita", line=dict(dash="dash", color="black")))
        for name, mdl in models.items():
            probs = mdl.predict_proba(X_test)[:, 1]
            prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)
            brier = brier_score_loss(y_test, probs)
            fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name=f"{name} ({fmt_br(brier, 4)})"))
        fig_cal.update_layout(
            title=dict(text="Curva de Calibração Probabilística", x=0.0, xanchor="left"),
            xaxis=dict(title="Probabilidade Média Prevista", range=[0, 1]),
            yaxis=dict(title="Fração Observada de Positivos", range=[0, 1]),
            separators=",.",
            height=460,
            margin=margin_cfg,
            legend=legend_cfg
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    with c_cm:
        cm = confusion_matrix(y_test, y_pred_thr)
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            labels=dict(x="Classe Prevista", y="Classe Real", color="Contagem"),
            x=["Falso Positivo (0)", "Confirmado (1)"],
            y=["Falso Positivo (0)", "Confirmado (1)"],
            color_continuous_scale="Blues"
        )
        fig_cm.update_layout(
            title=dict(text=f"Matriz de Confusão (Limiar = {fmt_br(THRESHOLD, 2)})", x=0.0, xanchor="left"),
            separators=",.",
            height=460,
            margin=margin_cfg
        )
        st.plotly_chart(fig_cm, use_container_width=True)

# Aba 3: Simulador Interativo
elif active_tab == "Simulador Interativo":
    st.markdown(
        '<h3 class="tab-section-title">Simulador Interativo de Predição e Análise de Sensibilidade ("E se...?")</h3>',
        unsafe_allow_html=True
    )
    st.markdown(
        "Os 16 campos abaixo alimentam diretamente o `Pipeline` serializado do Gradient Boosting Otimizado. "
        "Selecione um cenário base e altere qualquer parâmetro (em especial os 4 mais influentes, marcados com ★ Top 1 a Top 4) para verificar o impacto na probabilidade e na classificação."
    )

    prepared_records = [
        format_row_inputs(X_test.iloc[pos].to_dict(), raw_active_features, train_medians)
        for pos in range(len(X_test))
    ]
    X_test_sim_df = pd.DataFrame(prepared_records)[raw_active_features]
    all_test_probs = winner_model.predict_proba(X_test_sim_df)[:, 1]
    all_test_preds = (all_test_probs >= THRESHOLD).astype(int)

    exception_positions = np.where(all_test_preds != y_test.values)[0]
    if len(exception_positions) == 0:
        exception_positions = np.where((all_test_probs >= 0.25) & (all_test_probs <= 0.75))[0]
    if len(exception_positions) == 0:
        exception_positions = np.arange(len(X_test))

    sample_mode = st.radio(
        "Selecione o ponto de partida para preencher os 16 parâmetros:",
        [
            "1. Valores Medianos de Referência (Cenário Neutro)",
            "2. Amostra Aleatória do Conjunto de Teste (Geral)",
            "3. Exceções / Casos Limítrofes (Divergências do Catálogo)"
        ],
        horizontal=False,
        key="sim_sample_mode"
    )

    catalog_truth = None
    loaded_tag = "Cenário Base / Editado"
    active_sample_key = "neutral"
    nan_count = 0

    if sample_mode.startswith("2."):
        if "sample_idx_general" not in st.session_state:
            st.session_state["sample_idx_general"] = int(np.random.randint(0, len(X_test)))

        def _on_draw_general():
            st.session_state["sample_idx_general"] = int(np.random.randint(0, len(X_test)))

        st.button("Sortear Nova Amostra Aleatória do Teste", on_click=_on_draw_general)
        idx = st.session_state["sample_idx_general"]
        active_sample_key = f"gen_{idx}"
        raw_series = X_test.iloc[idx]
        nan_count = int(raw_series.isna().sum())
        base_row = prepared_records[idx]
        catalog_truth = "PLANETA CONFIRMADO (CONFIRMED)" if y_test.iloc[idx] == 1 else "FALSO POSITIVO (FALSE POSITIVE)"
        loaded_tag = f"Amostra Geral #{idx} (Conjunto de Teste)"

    elif sample_mode.startswith("3."):
        cur_exc = st.session_state.get("sample_idx_exc", None)
        if cur_exc is None or cur_exc not in exception_positions:
            st.session_state["sample_idx_exc"] = int(np.random.choice(exception_positions))

        def _on_draw_exception():
            prev_i = int(st.session_state.get("sample_idx_exc", -1))
            other_excs = [p for p in exception_positions if int(p) != prev_i]
            pool = other_excs if len(other_excs) > 0 else exception_positions
            st.session_state["sample_idx_exc"] = int(np.random.choice(pool))

        st.button("Sortear Outra Exceção / Caso Limítrofe", on_click=_on_draw_exception)
        idx = int(st.session_state["sample_idx_exc"])
        active_sample_key = f"exc_{idx}"
        raw_series = X_test.iloc[idx]
        nan_count = int(raw_series.isna().sum())
        base_row = prepared_records[idx]
        catalog_truth = "PLANETA CONFIRMADO (CONFIRMED)" if y_test.iloc[idx] == 1 else "FALSO POSITIVO (FALSE POSITIVE)"
        loaded_tag = f"Exceção / Caso Limítrofe #{idx} (Divergências em Limiar={fmt_br(THRESHOLD, 2)}: {len(exception_positions)}/{len(X_test)})"

    else:
        raw_neutral = {
            feat: train_medians.get(feat, FEATURE_LABELS.get(feat, (feat, 0.0, 1000.0, 1.0, ""))[3])
            for feat in raw_active_features
        }
        base_row = format_row_inputs(raw_neutral, raw_active_features, train_medians)

    is_neutral_mode = sample_mode.startswith("1.")

    if is_neutral_mode:
        st.caption("Cenário carregado: **Valores Medianos de Referência (Treino)** — Campos bloqueados para consulta da linha de base.")
    elif catalog_truth is not None:
        nan_note = f" | {nan_count} campo(s) ausente(s) no catálogo preenchido(s) com a mediana do treino." if nan_count > 0 else ""
        st.caption(f"Cenário carregado: **{loaded_tag}**{nan_note} — Edite qualquer campo abaixo usando vírgula decimal.")

    input_values = dict(base_row)
    validation_errors = {}
    cols = st.columns(4)
    for i, feat in enumerate(ui_features):
        label, lo, hi, _, help_txt = FEATURE_LABELS.get(feat, (feat, 0.0, 1000.0, 1.0, ""))
        default_val = base_row[feat]
        default_str = fmt_br_adaptive(default_val)
        with cols[i % 4]:
            raw_txt = st.text_input(
                label=f"{label}",
                value=default_str,
                key=f"sim_txt_{active_sample_key}_{feat}",
                disabled=is_neutral_mode,
                help=f"Variável `{feat}` ({fmt_br(lo, 2)} a {fmt_br(hi, 2)}): {help_txt}"
            )
            if is_neutral_mode:
                input_values[feat] = default_val
            else:
                parsed_val, err_msg = parse_br_float(raw_txt, float(lo), float(hi))
                if err_msg is not None:
                    validation_errors[feat] = err_msg
                    st.caption(f":red[⚠ {err_msg}]")
                    input_values[feat] = default_val
                else:
                    input_values[feat] = parsed_val

    is_edited = (not is_neutral_mode) and any(
        not np.isclose(input_values[f], base_row[f], rtol=1e-5, atol=1e-6)
        for f in ui_features
    )

    input_df = pd.DataFrame([input_values])[raw_active_features]
    prob_confirmed = float(winner_model.predict_proba(input_df)[0, 1])
    pred_label = "PLANETA CONFIRMADO (CONFIRMED)" if prob_confirmed >= THRESHOLD else "FALSO POSITIVO (FALSE POSITIVE)"

    st.divider()
    res1, res2, res3 = st.columns([0.85, 1.35, 1.5])
    res1.metric("Probabilidade Prevista", f"{fmt_br(prob_confirmed * 100, 2)}%")

    with res2:
        st.caption(f"Decisão do Modelo (Corte = {fmt_br(THRESHOLD * 100, 0)}%)")
        st.markdown(f"**{pred_label}**")

    with res3:
        if validation_errors:
            st.warning(
                f"**Atenção na digitação:** Corrija {len(validation_errors)} campo(s) destacado(s) em vermelho acima para calcular com o valor exato desejado."
            )
        elif is_neutral_mode:
            st.info(
                f"**Referência Mediana (Corte = {fmt_br(THRESHOLD * 100, 0)}%):** Predição obtida a partir das medianas do conjunto de treino "
                "(mesmos valores usados na imputação). Selecione a opção 2 ou 3 acima para editar os parâmetros."
            )
        else:
            cf_list = get_counterfactuals(
                winner_model, input_values, raw_active_features, THRESHOLD, max_suggestions=2
            )
            target_cls_txt = "PLANETA CONFIRMADO" if prob_confirmed < THRESHOLD else "FALSO POSITIVO"
            sug_parts = [
                f"**{name}** de `{fmt_br(cur, 2)}` para **`{fmt_br(new_v, 2)}`** *(probabilidade prevista passa para {fmt_br(new_p * 100, 1)}%)*"
                for name, cur, new_v, new_p, _ in cf_list
            ]
            any_flipped = any(flipped for _, _, _, _, flipped in cf_list)
            if any_flipped:
                sug_text = "Sugestão para inverter a classificação para **" + target_cls_txt + "**: altere " + " ou ".join(sug_parts) + "."
            else:
                sug_text = "Atributos de maior impacto rumo a **" + target_cls_txt + "**: altere " + " e ".join(sug_parts) + "."

            if is_edited:
                status_edit = "Alinhado ao Gabarito" if pred_label == catalog_truth else "Divergente do Gabarito"
                box_fn = st.success if pred_label == catalog_truth else st.warning
                box_fn(
                    f"**Gabarito Original no Catálogo NASA:** {catalog_truth} → **{status_edit} (Cenário Editado)**\n\n"
                    f"{sug_text}"
                )
            elif pred_label == catalog_truth:
                st.success(
                    f"**Gabarito no Catálogo NASA:** {catalog_truth} → **Acerto do Modelo**\n\n"
                    f"{sug_text}"
                )
            else:
                st.error(
                    f"**Gabarito no Catálogo NASA:** {catalog_truth} → **Divergência (Exceção)**\n\n"
                    f"{sug_text}"
                )

# Aba 4: Model Card
elif active_tab == "Model Card":
    st.markdown("""
<h3 class="tab-section-title">Model Card — Classificador de Exoplanetas Kepler (KOI)</h3>

## 1. Identificação e Arquitetura do Modelo
* **Projeto / Modelo:** Classificador de Disposição Astrofísica Kepler KOI (`GradientBoostingClassifier` otimizado)
* **Objetivo:** Classificação binária de Objetos de Interesse Kepler (*Kepler Objects of Interest* — KOI) entre **Planeta Confirmado** (`CONFIRMED = 1`) e **Falso Positivo** (`FALSE POSITIVE = 0`), com saída de probabilidade calibrada no limiar padrão de `0,50` (50%).
* **Estrutura do Pipeline (`scikit-learn`):**
  1. `SimpleImputer(strategy="median")` — preenchimento de valores ausentes pela mediana do conjunto de treino;
  2. `StandardScaler()` — padronização das escalas numéricas;
  3. `SelectKBest(score_func=mutual_info_classif, k=16)` — ordenação e retenção dos 16 atributos observacionais;
  4. `GradientBoostingClassifier` — conjunto de árvores por gradiente ajustado via `RandomizedSearchCV` (25 iterações, 5 folds estratificados).
* **Configuração Final Selecionada:** `n_estimators = 300`, `max_depth = 6`, `learning_rate = 0,2`, `min_samples_leaf = 5`, `subsample = 1,0`, `selector__k = 16`, `random_state = 42`.
* **Ambiente Técnico:** Python 3.x, `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`, `streamlit` e `plotly`.

---

## 2. Escopo de Aplicação
* **Uso Recomendado:** Triagem computacional e ranqueamento de candidatos a exoplanetas detectados por fotometria de trânsito no catálogo Kepler, auxiliando na priorização de alvos antes de campanhas observacionais complementares.
* **Público-Alvo:** Pesquisadores, analistas de dados astronômicos e estudantes trabalhando sobre curvas de luz e parâmetros orbitais do catálogo Kepler.
* **Fora de Escopo:**
  * Uso direto em catálogos de outras missões espaciais (*TESS*, *CoRoT*, *PLATO*) sem retreinamento e recalibração, devido a mudanças na cadência observacional, sensibilidade fotométrica e distribuição de magnitudes estelares (*covariate shift*).
  * Substituição de confirmação física independente (como velocidade radial ou validação fotométrica de alta resolução) para publicação de descoberta planetária.

---

## 3. Dados, Limpeza e Prevenção de Data Leakage
* **Origem:** Tabela acumulada de Objetos de Interesse Kepler, extraída diretamente via API TAP do *NASA Exoplanet Archive* (Caltech), com espelho estruturado no Kaggle.
* **Filtragem Aplicada Antes do Split:**
  * Da tabela bruta (9.564 registros), foram descartadas 1.977 instâncias com disposição pendente (`CANDIDATE`), restando **7.587 objetos** com rótulo definitivo (`CONFIRMED` ou `FALSE POSITIVE`).
  * Foram excluídos identificadores (`kepoi_name`, `kepler_name`), pontuações pré-calculadas de disposição (`koi_score`), flags de falso positivo (`koi_fpflag_*`) e colunas de erro (`*_err1`, `*_err2`), eliminando data leakage direto da variável-alvo (*target leakage*).
* **Particionamento Estratificado (`SEED = 42`):**
  * **Treino (80%):** 6.069 instâncias — 2.198 `CONFIRMED` (36,22%) e 3.871 `FALSE POSITIVE` (63,78%).
  * **Teste Independente (20%):** 1.518 instâncias — 550 `CONFIRMED` (36,23%) e 968 `FALSE POSITIVE` (63,77%), isolado antes de qualquer etapa de pré-processamento ou seleção.
* **Análise Exploratória e Importância dos Atributos:** Os dados apresentam assimetria à direita e *outliers* físicos (com diferenças entre classes pelo teste U de Mann-Whitney, `p < 0,0001`), o que motiva o uso da mediana na imputação. Tanto a **Mutual Information (MI)** quanto a **Importância de Gini (MDI)** apontaram os mesmos quatro preditores principais: `koi_prad` (MI = 0,2081; Gini = 0,1606), `koi_period` (MI = 0,1387; Gini = 0,0943), `koi_model_snr` (MI = 0,1285; Gini = 0,1375) e `koi_depth` (MI = 0,1198; Gini = 0,0780).

---

## 4. Seleção Estatística e Ajuste de Hiperparâmetros
* **Comparação de Algoritmos (CV Estratificada, 5 folds, Treino = 6.069):** Oito modelos foram avaliados em partições internas 80%–20% (~4.855 amostras de treino e ~1.214 de validação por fold, com `k = 12` no *benchmark* inicial).
* **Testes de Hipótese:**
  * **Friedman:** `χ² = 34,6000` (`p = 0,000013`), indicando diferença significativa entre os 8 classificadores.
  * **Wilcoxon Pareado (Gradient Boosting vs. Random Forest):** `W = 6,0000` (`p = 0,812500`), apontando empate estatístico na configuração padrão.
* **Justificativa da Escolha:** O *Gradient Boosting* seguiu para o *tuning* por apresentar menor variação entre folds (`±0,0031` contra `±0,0044` do Random Forest) e menor diferença treino-validação (`0,0142` contra `0,0355`). O ajuste via `RandomizedSearchCV` (25 iterações) elevou a AUC-ROC média de validação cruzada de `0,9647 ± 0,0031` para **`0,9784 ± 0,0020`**.

---

## 5. Resultados no Conjunto de Teste Independente (N = 1.518)
Avaliação única realizada após o fechamento das decisões metodológicas, utilizando o limiar padrão de decisão (`0,50`):

| Modelo | Acurácia | Precisão | Recall | F1-Score | AUC-ROC | PR-AUC | Brier Score *(menor é melhor)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Otimizado)** | **0,9361** | **0,9066** | **0,9182** | **0,9124** | **0,9824** | **0,9662** | **0,0527** |
| **Gradient Boosting (Padrão)** | 0,9137 | 0,8761 | 0,8873 | 0,8817 | 0,9684 | 0,9387 | 0,0655 |
| **Random Forest** | 0,9150 | 0,8891 | 0,8745 | 0,8818 | 0,9680 | 0,9369 | 0,0658 |
| **AdaBoost** | 0,8880 | 0,8299 | 0,8691 | 0,8490 | 0,9523 | 0,9093 | 0,1880 |
| **Decision Tree** | 0,8748 | 0,7857 | 0,9000 | 0,8390 | 0,9284 | 0,8279 | 0,0947 |
| **SVM** | 0,8353 | 0,7492 | 0,8200 | 0,7830 | 0,9096 | 0,8310 | 0,1170 |
| **Logistic Regression** | 0,8300 | 0,7526 | 0,7909 | 0,7713 | 0,8995 | 0,8016 | 0,1228 |
| **KNN** | 0,8215 | 0,7306 | 0,8036 | 0,7654 | 0,8870 | 0,7614 | 0,1301 |
| **Naive Bayes** | 0,6930 | 0,5432 | 0,9600 | 0,6938 | 0,8730 | 0,7285 | 0,3003 |

* **Consistência Treino-Teste:** O desempenho no teste (`AUC-ROC = 0,9824`) manteve-se alinhado à validação cruzada (`0,9784`), descartando *overfitting* após o aumento da profundidade máxima para 6 e do número de estimadores para 300.
* **Calibração:** O **Brier Score de `0,0527`** e a proximidade da curva de confiabilidade à diagonal ideal indicam que as probabilidades previstas são bem calibradas para ranqueamento de risco.

---

## 6. Limitações, Vieses e Interpretabilidade
* **Viés Instrumental do Catálogo:** O telescópio Kepler detecta com maior facilidade trânsitos profundos e frequentes (planetas de maior raio `koi_prad` e menor período orbital `koi_period`). Planetas pequenos ou de longo período apresentam menor relação sinal-ruído (`koi_model_snr`), elevando a incerteza do classificador nessa região do espaço de atributos.
* **Sensibilidade ao Limiar de Decisão:** O corte padrão de `0,50` equilibra precisão (`0,9066`) e sensibilidade (`0,9182`) na proporção observada da base (36,23% positivos). Em cenários onde o custo observacional de um falso alarme seja alto, a boa calibração do modelo permite adotar critérios mais restritivos de triagem sem alterar os pesos treinados.
* **Interpretabilidade Local:** Como o classificador combina 300 árvores de profundidade 6, a decisão individual não é legível diretamente como uma regra simples; recomenda-se inspecionar perturbações locais nos atributos principais (como disponível no simulador interativo do projeto) ao auditar casos limítrofes.
    """, unsafe_allow_html=True)