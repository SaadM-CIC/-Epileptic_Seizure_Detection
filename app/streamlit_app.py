"""Application Streamlit : exploration d'un EEG CHB-MIT et détection de crises.

Lancement (depuis la racine du projet) :
    streamlit run app/streamlit_app.py

L'application appelle uniquement les fonctions de ``src/`` : le code exécuté
est exactement celui des expériences.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src import brain_viz  # noqa: E402
from src.classification import scores  # noqa: E402
from src.data_loader import Record, list_records, load_record  # noqa: E402
from src.evaluation import event_metrics, window_metrics, windows_to_events  # noqa: E402
from src.feature_extraction import extract_all  # noqa: E402
from src.preprocessing import preprocess, segment, window_labels  # noqa: E402
from src.spectral_analysis import band_powers, stft_spectrogram, welch_psd  # noqa: E402
from src.wavelet_analysis import dwt_band_edges, dwt_decompose  # noqa: E402

st.set_page_config(page_title="Détection de crises EEG", layout="wide")
st.title("Détection automatique de crises épileptiques — CHB-MIT")
st.caption("Traitement du signal + Machine Learning classique (aucun réseau de neurones).")


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Lecture et filtrage de l'EDF…")
def load(path: str):
    x, fs, ch = load_record(Path(path))
    return x.astype(np.float32), fs, ch, preprocess(x, fs).astype(np.float32)


@st.cache_data(show_spinner="Extraction des caractéristiques (environ 15 s par heure)…")
def features_for(path: str):
    _, fs, ch, y = load(path)
    W, t = segment(y, fs, config.WINDOW_SEC, config.INTERICTAL_STEP_SEC)
    feats = pd.concat([extract_all(W[i:i + 600]) for i in range(0, len(W), 600)], ignore_index=True)
    return feats, t


with st.sidebar:
    st.header("1. Signal")
    cases = sorted(p.name for p in config.DATA_RAW.glob("chb*") if any(p.glob("*.edf")))
    source = st.radio("Source", ["Fichier du dataset", "Importer un EDF"],
                      index=0 if cases else 1)
    seizures: list[tuple[float, float]] = []
    path, case = None, None
    if source == "Fichier du dataset":
        if not cases:
            st.warning("Aucun EDF dans data/raw. Lance d'abord `python -m scripts.download_data`.")
            st.stop()
        case = st.selectbox("Cas", cases)
        recs = [r for r in list_records(case) if r.path.exists()]
        rec = st.selectbox("Enregistrement", recs,
                           format_func=lambda r: f"{r.name}  ({len(r.seizures)} crise(s))")
        path, seizures = str(rec.path), rec.seizures
    else:
        up = st.file_uploader("Fichier EDF (montage bipolaire CHB-MIT)", type=["edf"])
        if up is None:
            if cases:
                st.info("Importe un fichier EDF pour commencer.")
            else:
                st.info("Aucun EDF n'est inclus dans cette version. Importe un fichier EDF pour commencer.")
            st.stop()
        tmp = Path(tempfile.gettempdir()) / up.name
        tmp.write_bytes(up.getbuffer())
        path = str(tmp)
        txt = st.text_input("Crises connues (début-fin en s, séparées par des virgules)", "")
        for part in filter(None, (p.strip() for p in txt.split(","))):
            a, b = part.split("-")
            seizures.append((float(a), float(b)))

try:
    raw, fs, channels, filt = load(path)
except KeyError as e:
    st.error(f"Montage incompatible : {e}")
    st.stop()

duration = raw.shape[1] / fs
with st.sidebar:
    st.header("2. Affichage")
    ch = st.selectbox("Canal", channels, index=channels.index("FP1-F7") if "FP1-F7" in channels else 0)
    default_t = max(0.0, seizures[0][0] - 20) if seizures else 0.0
    t0 = st.slider("Début de la vue (s)", 0.0, max(0.0, duration - 10), float(default_t), 1.0)
    span = st.slider("Durée de la vue (s)", 5, 120, 60)

ci = channels.index(ch)
i0, i1 = int(t0 * fs), int(min(duration, t0 + span) * fs)
tt = np.arange(i0, i1) / fs

tab_sig, tab_spec, tab_stft, tab_wav, tab_feat, tab_clf, tab_brain = st.tabs(
    ["Signal brut et filtré", "Spectre", "Spectrogramme STFT", "Ondelettes", "Caractéristiques", "Classification",
     "Cerveau 3D"])


@st.cache_data(show_spinner="Calcul de l'activité par voie…")
def brain_scores(path: str):
    _, fs_, _, y = load(path)
    return brain_viz.activity_scores(y, fs_)


def shade_seizures(fig, row=None, col=None):
    for s, e in seizures:
        kw = dict(row=row, col=col) if row else {}
        fig.add_vrect(x0=s, x1=e, fillcolor="red", opacity=0.12, line_width=0, **kw)


with tab_sig:
    st.markdown("Le filtrage passe-bande 0,5–40 Hz (Butterworth d'ordre 4, aller-retour) "
                "et le notch à 60 Hz enlèvent la dérive lente, l'EMG et le secteur. "
                "Zone rouge : crise annotée.")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Brut", "Filtré"))
    fig.add_trace(go.Scattergl(x=tt, y=raw[ci, i0:i1], line=dict(width=0.8)), 1, 1)
    fig.add_trace(go.Scattergl(x=tt, y=filt[ci, i0:i1], line=dict(width=0.8)), 2, 1)
    shade_seizures(fig, 1, 1); shade_seizures(fig, 2, 1)
    fig.update_xaxes(range=[tt[0], tt[-1]], title_text="Temps (s)", row=2, col=1)
    fig.update_yaxes(title_text="µV")
    fig.update_layout(height=520, showlegend=False)
    st.plotly_chart(fig, width="stretch")

with tab_spec:
    st.markdown("DSP de Welch (segments de 1 s, 50 % de recouvrement) sur la vue courante.")
    f, P_raw = welch_psd(raw[ci, i0:i1], fs, nperseg=int(2 * fs))
    _, P_f = welch_psd(filt[ci, i0:i1], fs, nperseg=int(2 * fs))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f, y=P_raw, name="brut"))
    fig.add_trace(go.Scatter(x=f, y=P_f, name="filtré"))
    for name, (a, b) in config.BANDS.items():
        fig.add_vrect(x0=a, x1=b, opacity=0.05, line_width=0, annotation_text=name)
    fig.update_yaxes(type="log", title_text="µV²/Hz")
    fig.update_xaxes(title_text="Fréquence (Hz)", range=[0, 80])
    st.plotly_chart(fig, width="stretch")
    bp = band_powers(f, P_f)
    st.dataframe(pd.DataFrame({k.replace("rbp_", ""): [float(v)] for k, v in bp.items() if k.startswith("rbp_")},
                              index=["puissance relative"]))

with tab_stft:
    nper = st.select_slider("Longueur de fenêtre STFT (échantillons)", [64, 128, 256, 512], 256)
    f, t, S = stft_spectrogram(filt[ci, i0:i1], fs, nperseg=nper, noverlap=nper * 3 // 4)
    m = f <= 45
    fig = go.Figure(go.Heatmap(x=t + t0, y=f[m], z=10 * np.log10(S[m] + 1e-6), colorscale="Viridis",
                               colorbar=dict(title="dB")))
    shade_seizures(fig)
    fig.update_layout(xaxis_title="Temps (s)", yaxis_title="Fréquence (Hz)", height=450)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Résolution : Δf = {fs / nper:.2f} Hz, Δt = {nper / fs:.2f} s — compromis de Heisenberg-Gabor.")

with tab_wav:
    wav = st.selectbox("Ondelette mère", ["db4", "db8", "sym5", "coif3"])
    lev = st.slider("Niveau de décomposition", 3, 7, config.DWT_LEVEL)
    coeffs = dwt_decompose(filt[ci, i0:i1], wav, lev)
    edges = dwt_band_edges(fs, lev)
    fig = make_subplots(rows=len(coeffs), cols=1, shared_xaxes=False,
                        subplot_titles=[f"{n} ({a:.1f}–{b:.1f} Hz)" for n, (a, b) in edges])
    for k, c in enumerate(coeffs):
        fig.add_trace(go.Scattergl(x=np.linspace(t0, t0 + span, len(c)), y=c, line=dict(width=0.7)), k + 1, 1)
    fig.update_layout(height=130 * len(coeffs), showlegend=False)
    st.plotly_chart(fig, width="stretch")
    E = np.array([np.sum(c ** 2) for c in coeffs])
    st.bar_chart(pd.Series(E / E.sum(), index=[n for n, _ in edges], name="énergie relative"))

with tab_feat:
    st.markdown("Caractéristiques de la fenêtre de 2 s qui commence au début de la vue.")
    W = filt[None, :, i0:i0 + int(config.WINDOW_SEC * fs)]
    if W.shape[-1] == int(config.WINDOW_SEC * fs):
        F = extract_all(W, channels).T
        F.columns = ["valeur"]
        F["famille"] = [c.split("__")[0] for c in F.index]
        F["caractéristique"] = [c.split("__")[1] for c in F.index]
        F["canal"] = [c.split("__")[2] for c in F.index]
        fam = st.multiselect("Familles", sorted(F.famille.unique()), ["time", "freq", "hjorth", "nonlin"])
        st.dataframe(F[F.famille.isin(fam) & (F.canal == ch)][["famille", "caractéristique", "valeur"]],
                     width="stretch", height=420)

with tab_clf:
    models = sorted((config.MODELS_DIR).glob("*.joblib"))
    if not models:
        st.warning("Aucun modèle dans models/. Lance `python -m scripts.train_final_models`.")
        st.stop()
    default = None
    if case:
        own = [m for m in models if m.stem.endswith("without_" + config.PATIENT_OF_CASE[case])]
        default = own[0] if own else None
    mpath = st.selectbox("Modèle", models, index=models.index(default) if default in models else 0,
                         format_func=lambda p: p.name)
    if case and not mpath.stem.endswith("without_" + config.PATIENT_OF_CASE[case]):
        st.warning("Ce modèle a pu voir ce patient à l'entraînement : les métriques seraient optimistes. "
                   "Choisis le modèle « without_" + config.PATIENT_OF_CASE[case] + " ».")
    thr = st.slider("Seuil de décision", 0.05, 0.95, 0.5, 0.05)
    k = st.slider("Lissage : k fenêtres positives sur n = 3", 1, 3, config.EVENT_K)
    if st.button("Lancer la classification", type="primary"):
        bundle = joblib.load(mpath)
        feats, t = features_for(path)
        proba = scores(bundle["pipeline"], feats[bundle["columns"]].to_numpy(np.float32))
        alarms = windows_to_events(t, proba, thr, k, config.EVENT_N)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t + config.WINDOW_SEC, y=proba, name="score", line=dict(width=1)))
        fig.add_hline(y=thr, line_dash="dash")
        shade_seizures(fig)
        for a, b in alarms:
            fig.add_vrect(x0=a, x1=b + 0.5, fillcolor="orange", opacity=0.35, line_width=0)
        fig.update_layout(xaxis_title="Temps (s)", yaxis_title="score de crise", height=380,
                          title="Rouge : crises annotées · Orange : alarmes")
        st.plotly_chart(fig, width="stretch")
        labels = window_labels(t, config.WINDOW_SEC, seizures)
        if seizures:
            wm = window_metrics(labels, proba, thr)
            em = event_metrics(alarms, seizures, duration)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sensibilité (fenêtres)", f"{wm['sensitivity']:.2f}")
            c2.metric("Spécificité (fenêtres)", f"{wm['specificity']:.3f}")
            c3.metric("Crises détectées", f"{em['detected']} / {em['n_seizures']}")
            c4.metric("Fausses alarmes", f"{em['false_alarms']} en {em['interictal_hours']:.1f} h")
            if em["latencies"]:
                st.write("Latence de détection (s) :", ", ".join(f"{x:.0f}" for x in em["latencies"]))
            st.write("Matrice de confusion (fenêtres) :")
            st.dataframe(pd.DataFrame([[wm["tn"], wm["fp"]], [wm["fn"], wm["tp"]]],
                                      index=["réel 0", "réel 1"], columns=["prédit 0", "prédit 1"]))
        else:
            st.write(f"{len(alarms)} alarme(s) sur {duration / 3600:.1f} h, aucune crise annotée.")
        st.json(bundle.get("info", {}))


with tab_brain:
    st.subheader("Cerveau 3D synchronisé avec l'EEG")
    st.caption(
        "Modèle **schématique** (deux hémisphères, pas une IRM du patient) avec les 19 électrodes 10-20 "
        "à leurs positions standard. La couleur est un score d'activité par voie : énergie 1-12 Hz de la "
        "fenêtre de 2 s, comparée à l'habitude de cette voie sur tout l'enregistrement (score z robuste). "
        f"Au-dessus de {brain_viz.Z_ABNORMAL:g}, l'activité est nettement anormale. Ce score est descriptif : "
        "il ne remplace pas le classifieur. Tourner : clic gauche ; zoomer : molette ; "
        "lecture : bouton ▶ ou curseur sous le signal.")
    Zb, tb = brain_scores(path)
    region = st.selectbox("Région à examiner", ["(aucune)"] + list(brain_viz.REGIONS))
    region = None if region == "(aucune)" else region
    sig_ch = brain_viz.REGIONS[region][0][0] if region else ch
    m = (tb >= t0) & (tb <= t0 + span)
    if m.sum() < 2:
        st.info("Vue trop courte : augmente la durée dans la barre latérale.")
    else:
        sig = filt[channels.index(sig_ch), i0:i1]
        fig = brain_viz.brain_figure(Zb[m], tb[m], channels, sig[::2], tt[::2], sig_ch, seizures, region)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Signal affiché : {sig_ch}. Fenêtre : {t0:.0f}-{t0 + span:.0f} s (la barre latérale règle la vue).")
        rows = []
        for r in brain_viz.REGIONS:
            d = brain_viz.region_summary(Zb[m], tb[m], channels, r)
            rows.append({"région": r, "score z max": round(d["z_max"], 1), "instant du max (s)": d["t_max"],
                         "fenêtres anormales (%)": round(100 * d["part_anormale"], 1)})
        if region:
            d = brain_viz.region_summary(Zb[m], tb[m], channels, region)
            c1, c2, c3 = st.columns(3)
            c1.metric("Score z max", f"{d['z_max']:.1f}")
            c2.metric("Instant du max", f"{d['t_max']:.0f} s")
            c3.metric("Fenêtres anormales", f"{100 * d['part_anormale']:.0f} %")
            st.markdown(f"**{region}** ; voies : {d['voies']}. {d['rôle']}")
            fz = go.Figure(go.Scatter(x=tb[m], y=d["z"], mode="lines", name=region))
            fz.add_hline(y=brain_viz.Z_ABNORMAL, line_dash="dash", line_color="red")
            for s_, e_ in seizures:
                fz.add_vrect(x0=s_, x1=e_, fillcolor="red", opacity=0.12, line_width=0)
            fz.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Temps (s)",
                             yaxis_title="score z", xaxis_range=[t0, t0 + span])
            st.plotly_chart(fz, width="stretch")
        st.dataframe(pd.DataFrame(rows).sort_values("score z max", ascending=False), hide_index=True)
