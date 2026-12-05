"""Tableau de bord Streamlit (style « blueprint »). Lancer : streamlit run app/streamlit_app.py
L'API doit tourner pour la page Prédiction (variable API_URL, par défaut http://localhost:8000)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import requests
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from app import theme as T
from src.config import FAILURE_HORIZON, RUL_CAP, ROOT, SENSOR_COLS, SETTING_COLS, get_model_dir
from src.data.load import add_failure_label, add_rul, load_cmapss, load_test_rul
from src.models.predict import Predictor

API_URL = os.getenv("API_URL", "http://localhost:8000")
PAGES = ["Données", "Indicateurs", "Prédiction"]
TITLES = {"Données": ("01", "Exploration des données"), "Indicateurs": ("02", "Indicateurs des modèles"),
          "Prédiction": ("03", "Prédiction de l'état moteur")}

st.set_page_config(page_title="Maintenance prédictive", layout="wide")
st.html(T.CSS)


def meta() -> dict | None:
    p = get_model_dir() / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def train_data():
    return add_failure_label(add_rul(load_cmapss("train")))


@st.cache_data
def test_data():
    return load_cmapss("test"), load_test_rul()


@st.cache_data(show_spinner="Évaluation sur les moteurs de test…")
def test_eval(stamp: float) -> pd.DataFrame:
    p, (test, truth) = Predictor(), test_data()
    rows = []
    for u, g in test.groupby("unit_id"):
        r = p.predict_engine(g.drop(columns="unit_id").tail(60))
        rows.append({"unit_id": u, "rul_true": min(int(truth.loc[u]), RUL_CAP),
                     "rul_pred": r["rul_cycles"], "risk": r["risk_level"]})
    return pd.DataFrame(rows)


def call_api(window: pd.DataFrame):
    payload = {"readings": window.to_dict("records")}
    try:
        a = requests.post(f"{API_URL}/predict/failure", json=payload, timeout=30)
        b = requests.post(f"{API_URL}/predict/rul", json=payload, timeout=30)
    except requests.RequestException:
        return None, f"API injoignable à l'adresse {API_URL}. Démarrez-la avec : uvicorn api.main:app"
    if a.status_code != 200 or b.status_code != 200:
        return None, f"Erreur API {a.status_code} : {a.text[:160]}"
    return {**a.json(), **b.json()}, None


@st.cache_data(ttl=30)
def llm_configured() -> bool:
    try:
        return bool(requests.get(f"{API_URL}/health", timeout=5).json().get("llm_configured"))
    except (requests.RequestException, ValueError):
        return False


LLM_MSG = {"no_key": "Clé Gemini absente",
           "error": "Gemini indisponible (réseau, quota ou clé invalide)",
           "rejected": "la reformulation contenait des chiffres non vérifiables"}


def call_explain(window: pd.DataFrame, use_llm: bool = False):
    try:
        r = requests.post(f"{API_URL}/explain", params={"use_llm": str(use_llm).lower()},
                          json={"readings": window.to_dict("records")}, timeout=120)
    except requests.RequestException:
        return None
    return r.json() if r.status_code == 200 else None


def panel(key: str, html: str):
    with st.container(key=key):
        st.html(html)


# ------------------------------------------------------------------ header
c_title, c_nav = st.columns([3, 2], vertical_alignment="center")
with c_nav:
    sel = st.segmented_control("Navigation", PAGES, default="Prédiction", selection_mode="single",
                               label_visibility="collapsed", key="nav")
page = sel or st.session_state.get("_page", "Prédiction")  # clicking the active tab must not blank the page
st.session_state["_page"] = page
sheet, title = TITLES[page]
with c_title:
    st.html(f'<p class="lbl" style="margin:0 0 4px">PMX · Flotte turboréacteurs · Planche {sheet}</p><h1 class="ttl">{title}</h1>')
st.html('<div class="rule"></div>')
M = meta()


# ------------------------------------------------------------------ pages
def page_data():
    try:
        df = train_data()
    except FileNotFoundError as e:
        st.error(str(e))
        return
    k = st.columns(3, gap="large")
    for col, (name, lab, val, unit) in zip(k, [
        ("k_a", "Moteurs", f"{df.unit_id.nunique()}", ""),
        ("k_b", "Cycles (lignes)", f"{len(df):,}".replace(",", " "), ""),
        ("k_c", f"Lignes à risque (RUL ≤ {FAILURE_HORIZON})", f"{df.imminent_failure.mean() * 100:.1f}", "%")]):
        with col:
            panel(name, T.kpi(lab, val, unit))
    st.html("<div style='height:24px'></div>")
    left, right = st.columns([1.6, 1], gap="large")
    with left, st.container(key="p_curves"):
        st.html('<p class="lbl">Courbes de dégradation</p>')
        unit = st.selectbox("Moteur", sorted(df.unit_id.unique()))
        sensors = st.multiselect("Capteurs", SENSOR_COLS, default=["sensor_2", "sensor_7", "sensor_11"])
        eng = df[df.unit_id == unit]
        fig, ax = T.bp_fig(7, 3.2)
        for s, col in zip(sensors, [T.AMBER, T.ICE, T.GREEN, T.RED, "#C9A7FF"]):
            v = eng[s]
            ax.plot(eng.cycle, (v - v.mean()) / (v.std() + 1e-9), label=s, color=col, lw=1.4)
        ax.set_xlabel("cycle", color=T.MUTED, fontsize=9)
        ax.set_ylabel("valeur centrée-réduite", color=T.MUTED, fontsize=9)
        if sensors:
            ax.legend(facecolor="none", edgecolor=T.LINE, labelcolor=T.TEXT, fontsize=8)
        T.show(fig)
    with right, st.container(key="p_life"):
        st.html('<p class="lbl">Durée de vie des moteurs</p>')
        fig, ax = T.bp_fig(4, 3.6)
        ax.hist(df.groupby("unit_id").cycle.max(), bins=20, color=T.ICE, edgecolor=T.BG)
        ax.set_xlabel("cycles avant panne", color=T.MUTED, fontsize=9)
        ax.set_ylabel("moteurs", color=T.MUTED, fontsize=9)
        T.show(fig)


def page_indicators():
    if M is None:
        st.error("Aucun modèle entraîné. Lancez : python -m src.models.train")
        return
    t = M["test"]
    st.html(f'<p class="mono" style="font-size:12px;color:{T.MUTED};margin:0 0 16px">Meilleur régresseur : {M["best_regressor"]} · '
            f'meilleur classifieur : {M["best_classifier"]} · seuil d\'alerte : {M["alert_threshold"]:.3f}</p>')
    k = st.columns(4, gap="large")
    for i, (col, (lab, val, unit)) in enumerate(zip(k, [
        ("RMSE de la RUL (test)", f"{t['rul_rmse']:.1f}", "cycles"), ("MAE de la RUL (test)", f"{t['rul_mae']:.1f}", "cycles"),
        ("Score NASA (test)", f"{t['rul_nasa']:.0f}", ""), ("Rappel panne (test)", f"{t['failure_recall']:.2f}", "")])):
        with col:
            panel(f"k_{i}", T.kpi(lab, val, unit))
    st.html("<div style='height:24px'></div>")
    ev = test_eval(os.path.getmtime(get_model_dir() / "meta.json"))
    a, b = st.columns(2, gap="large")
    with a, st.container(key="p_scatter"):
        st.html('<p class="lbl">RUL prédite vs RUL réelle (moteurs de test)</p>')
        fig, ax = T.bp_fig(5, 3.6)
        ax.scatter(ev.rul_true, ev.rul_pred, s=16, color=T.AMBER)
        ax.plot([0, RUL_CAP], [0, RUL_CAP], color=T.ICE, lw=1, ls="--")
        ax.set_xlabel("RUL réelle (cycles)", color=T.MUTED, fontsize=9)
        ax.set_ylabel("RUL prédite (cycles)", color=T.MUTED, fontsize=9)
        T.show(fig)
    with b, st.container(key="p_risk"):
        st.html('<p class="lbl">Répartition des niveaux de risque</p>')
        counts = ev.risk.value_counts().reindex(["green", "orange", "red"]).fillna(0)
        fig, ax = T.bp_fig(5, 3.6)
        ax.bar([T.LEVELS[k][0] for k in counts.index], counts.values, color=[T.LEVELS[k][1] for k in counts.index])
        ax.set_ylabel("moteurs", color=T.MUTED, fontsize=9)
        T.show(fig)
    if "confusion" in M:
        st.html("<div style='height:24px'></div>")
        c, d = st.columns(2, gap="large")
        with c, st.container(key="p_conf"):
            st.html('<p class="lbl">Matrice de confusion · moteurs de test</p>')
            cm = np.array(M["confusion"]["test"])
            fig, ax = T.bp_fig(4.2, 3.4)
            ax.grid(False)
            ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("bp", [T.PANEL, T.AMBER]))
            ax.set_xticks([0, 1], ["Pas d'alerte", "Alerte"])
            ax.set_yticks([0, 1], ["Pas de panne\nimminente", "Panne\nimminente"])
            ax.set_xlabel("prédit", color=T.MUTED, fontsize=9)
            ax.set_ylabel("réel", color=T.MUTED, fontsize=9)
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, int(v), ha="center", va="center", color=T.TEXT, fontsize=16, fontweight="bold")
            T.show(fig)
            tn, fp, fn, tp = (int(v) for v in cm.ravel())
            st.html(f'<p class="mono" style="font-size:12px;color:{T.MUTED};margin:0">{tp} pannes détectées · '
                    f'{fn} manquées · {fp} fausses alertes</p>')
        with d, st.container(key="p_thr"):
            st.html('<p class="lbl">Choix du seuil d\'alerte</p>')
            sw = pd.DataFrame(M["threshold_sweep"])
            fig, ax = T.bp_fig(5, 3.4)
            ax.plot(sw.threshold, sw.recall, color=T.AMBER, lw=1.8, label="rappel")
            ax.plot(sw.threshold, sw.precision, color=T.ICE, lw=1.8, label="précision")
            ax.axvline(M["alert_threshold"], color=T.RED, ls="--", lw=1)
            ax.set_xlabel("seuil de probabilité", color=T.MUTED, fontsize=9)
            ax.legend(facecolor="none", edgecolor=T.LINE, labelcolor=T.TEXT, fontsize=8)
            T.show(fig)
            st.html(f'<p class="mono" style="font-size:12px;line-height:1.6;color:{T.MUTED};margin:0">'
                    f'Règle : {M["threshold_rule"]}. Seuil retenu : {M["alert_threshold"]:.2f} (ligne rouge).</p>')
    else:
        st.info("Réentraînez le modèle (FORCE_RETRAIN=1) pour afficher la matrice de confusion et le choix du seuil.")
    st.html("<div style='height:24px'></div>")
    with st.container(key="p_cv"):
        st.html('<p class="lbl">Validation croisée (GroupKFold par moteur)</p>')
        st.dataframe(pd.DataFrame(M["cv"]["rul"]).T.rename_axis("Modèle RUL"), width="stretch")
        st.dataframe(pd.DataFrame(M["cv"]["failure"]).T.rename_axis("Modèle panne"), width="stretch")
        shap_png = ROOT / "docs" / "shap_summary.png"
        if shap_png.exists():
            st.html('<p class="lbl" style="margin-top:16px">Ce qui guide les prédictions (SHAP)</p>')
            st.image(str(shap_png))


def page_prediction():
    c1, c2, c3 = st.columns([1.0, 1.9, 1.3], gap="large")
    window, truth_txt, run = None, "", False
    with c1, st.container(key="p_input"):
        st.html('<p class="lbl">01 · Entrée</p>')
        mode = st.radio("Source", ["Moteur de test", "Fichier CSV"], horizontal=True)
        if mode == "Moteur de test":
            try:
                test, truth = test_data()
            except FileNotFoundError as e:
                st.error(str(e))
                return
            unit = st.selectbox("Moteur", sorted(test.unit_id.unique()))
            eng = test[test.unit_id == unit]
            lo, hi = int(eng.cycle.min()), int(eng.cycle.max())
            cycle = st.slider("Cycle courant", lo, hi, hi)
            window = eng[eng.cycle <= cycle].tail(60).drop(columns="unit_id")
            if cycle == hi:
                truth_txt = f"RUL réelle officielle au dernier cycle : {int(truth.loc[unit])}"
        else:
            up = st.file_uploader("CSV : cycle, setting_1-3, sensor_1-21", type="csv")
            if up is not None:
                window = pd.read_csv(up).tail(60)
                missing = set(["cycle"] + SETTING_COLS + SENSOR_COLS) - set(window.columns)
                if missing:
                    st.error(f"Colonnes manquantes : {', '.join(sorted(missing)[:5])}…")
                    window = None
        run = st.button("Lancer la prédiction", width="stretch")
        st.html(f'<p class="mono" style="margin:0;font-size:12px;line-height:1.6;color:{T.MUTED}">'
                f'Utilise les 60 derniers cycles du moteur. {truth_txt}</p>')
    if window is not None and (run or "res" not in st.session_state):
        st.session_state.res, st.session_state.err = call_api(window)
        st.session_state.expl, st.session_state.llm, st.session_state.window = None, None, window
        if st.session_state.res is not None:
            with st.spinner("Calcul de l'explication…"):
                st.session_state.expl = call_explain(window)
    with c2, st.container(key="p_schema"):
        st.html('<p class="lbl">02 · Stations de capteurs</p>')
        ok = window is not None and len(window) > 1
        st.image(T.schematic_svg(window["sensor_2"].to_numpy() if ok else (), window["sensor_7"].to_numpy() if ok else ()),
                 width="stretch")
    with c3, st.container(key="p_result"):
        st.html(T.result_html(st.session_state.get("res"), st.session_state.get("err")))
    expl = st.session_state.get("expl")
    if expl:
        st.html("<div style='height:24px'></div>")
        with st.container(key="p_explain"):
            st.html('<p class="lbl">04 · Explication de ce résultat</p>')
            ta, tb = st.columns([1.2, 1], gap="large")
            with ta:
                llm = st.session_state.get("llm")
                if llm and llm["llm"]["text"]:
                    st.html('<p class="lbl" style="color:#FFB547">Reformulé par Gemini</p>'
                            + T.paragraphs_html([llm["llm"]["text"]]))
                    with st.expander("Explication de base (règles)"):
                        st.html(T.paragraphs_html(expl["paragraphs"]))
                else:
                    st.html(T.paragraphs_html(expl["paragraphs"]))
                    if llm:
                        st.caption(f"{LLM_MSG[llm['llm']['status']]} : explication de base affichée.")
                        if llm["llm"].get("detail"):
                            st.caption(f"Détail technique : {llm['llm']['detail']}")
                on = llm_configured()
                if st.button("Reformuler avec l'IA (Gemini)", disabled=not on,
                             help=None if on else "Ajoutez GEMINI_API_KEY dans le fichier .env puis relancez l'API."):
                    with st.spinner("Reformulation en cours…"):
                        st.session_state.llm = call_explain(st.session_state.window, use_llm=True)
                    st.rerun()
            with tb:
                st.html('<p class="lbl">Contribution des signaux à la RUL (cycles)</p>')
                fs = expl["factors"][::-1]
                fig, ax = T.bp_fig(5, 2.8)
                ax.barh([f["short"] for f in fs], [f["contribution"] for f in fs],
                        color=[T.RED if f["contribution"] < 0 else T.GREEN for f in fs])
                ax.axvline(0, color=T.ICE, lw=1)
                ax.set_xlabel("← raccourcit la RUL        rallonge la RUL →", color=T.MUTED, fontsize=8)
                T.show(fig)


{"Données": page_data, "Indicateurs": page_indicators, "Prédiction": page_prediction}[page]()

model_name = M["best_regressor"] if M else "—"
st.html(f'<div class="foot"><span>Doc PMX-UI-03</span><span>Jeu de données C-MAPSS FD001</span>'
        f'<span>Modèle {model_name}</span><span>Statut : v1</span></div>')