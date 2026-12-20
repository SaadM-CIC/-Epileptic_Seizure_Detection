"""Visualisation 3D du cerveau synchronisée avec l'EEG (Plotly).

Principe
--------
- Les 19 électrodes du système 10-20 utilisées par CHB-MIT sont placées à leurs
  coordonnées standard (gabarit MNI « standard_1020 » de MNE, en mm ; x vers la
  droite, y vers l'avant, z vers le haut).
- Chaque voie bipolaire (ex. F7-T7) mesure l'activité entre deux électrodes :
  on la situe au milieu du segment qui les relie, projeté sur la surface.
- Le cerveau est un modèle SCHÉMATIQUE (deux hémisphères ellipsoïdaux avec un
  relief de circonvolutions), pas une IRM du patient : il sert à situer les
  régions, pas à localiser une source avec précision.
- L'activité « anormale » d'une voie, fenêtre par fenêtre, est un score robuste :
  z = (log RMS − médiane) / (1,4826 × MAD), la médiane et la MAD étant prises sur
  tout l'enregistrement, après filtrage 1-12 Hz (bande des rythmes de crise de
  chb01). z > 2 signale une énergie nettement au-dessus de l'habitude de cette
  voie. Ce score est descriptif : ce n'est pas la sortie du classifieur.
- La couleur de la surface est interpolée entre les voies par pondération
  inverse de la distance (IDW), une interpolation spatiale simple et classique.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Coordonnées 10-20 (mm), gabarit standard_1020 de MNE-Python.
ELECTRODES = {
    "FP1": (-29.4, 83.9, -7.0), "FP2": (29.9, 84.9, -7.1),
    "F7": (-70.3, 42.5, -11.4), "F3": (-50.2, 53.1, 42.2), "FZ": (0.3, 58.5, 66.5),
    "F4": (51.8, 54.3, 40.8), "F8": (73.0, 44.4, -12.0),
    "T7": (-84.2, -16.0, -9.3), "C3": (-65.4, -11.6, 64.4), "CZ": (0.4, -9.2, 100.2),
    "C4": (67.1, -10.9, 63.6), "T8": (85.1, -15.0, -9.5),
    "P7": (-72.4, -73.5, -2.5), "P3": (-53.0, -78.8, 55.9), "PZ": (0.3, -81.1, 82.6),
    "P4": (55.7, -78.6, 56.6), "P8": (73.1, -73.1, -2.5),
    "O1": (-29.4, -112.4, 8.8), "O2": (29.8, -112.2, 8.8),
}

# Régions : voies bipolaires qui les couvrent et rôle fonctionnel général.
REGIONS = {
    "Frontal gauche": (["FP1-F7", "FP1-F3", "F3-C3"],
                       "Planification, attention, contrôle moteur volontaire (côté droit du corps)."),
    "Frontal droit": (["FP2-F8", "FP2-F4", "F4-C4"],
                      "Planification, attention, contrôle moteur volontaire (côté gauche du corps)."),
    "Temporal gauche": (["F7-T7", "T7-P7"],
                        "Mémoire, audition et langage (souvent dominant à gauche). Siège fréquent des épilepsies focales."),
    "Temporal droit": (["F8-T8", "T8-P8"],
                       "Mémoire, audition, reconnaissance des visages et de la musique. Siège fréquent des épilepsies focales."),
    "Pariétal gauche": (["C3-P3"], "Sensations du corps (côté droit), orientation dans l'espace, calcul."),
    "Pariétal droit": (["C4-P4"], "Sensations du corps (côté gauche), attention spatiale."),
    "Occipital gauche": (["P7-O1", "P3-O1"], "Vision (champ visuel droit)."),
    "Occipital droit": (["P8-O2", "P4-O2"], "Vision (champ visuel gauche)."),
    "Ligne médiane": (["FZ-CZ", "CZ-PZ"], "Aires motrices et sensitives des membres inférieurs, intégration des deux hémisphères."),
}

Z_ABNORMAL = 2.0
BAND = (1.0, 12.0)  # rythmes de crise de chb01 : delta à alpha (section 6 du rapport)


def channel_positions(channels: list[str]) -> np.ndarray:
    """Milieu de chaque paire bipolaire, projeté sur la sphère des électrodes."""
    pos = []
    for ch in channels:
        a, b = ch.upper().split("-")
        m = (np.array(ELECTRODES[a]) + np.array(ELECTRODES[b])) / 2
        r = (np.linalg.norm(ELECTRODES[a]) + np.linalg.norm(ELECTRODES[b])) / 2
        pos.append(m / np.linalg.norm(m) * r)
    return np.array(pos)


def activity_scores(y: np.ndarray, fs: float, win: float = 2.0, step: float = 1.0):
    """Score robuste z par voie et par fenêtre, sur la bande 1-12 Hz. Renvoie (Z [K, C], centres des fenêtres en s)."""
    from scipy.signal import butter, sosfiltfilt
    y = sosfiltfilt(butter(4, BAND, "bandpass", fs=fs, output="sos"), y, axis=1)
    L, S = int(win * fs), int(step * fs)
    starts = np.arange(0, y.shape[1] - L + 1, S)
    idx = starts[:, None] + np.arange(L)[None, :]
    rms = np.sqrt((y[:, idx] ** 2).mean(-1)).T  # [K, C]
    lr = np.log10(rms + 1e-9)
    med = np.median(lr, axis=0)
    mad = 1.4826 * np.median(np.abs(lr - med), axis=0) + 1e-9
    return (lr - med) / mad, (starts + L / 2) / fs


def brain_mesh(n_u: int = 48, n_v: int = 36):
    """Deux hémisphères ellipsoïdaux avec un relief de circonvolutions (modèle schématique)."""
    meshes = []
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n_u), np.linspace(0.02, np.pi - 0.02, n_v))
    for side in (-1, 1):
        bump = 1 + 0.03 * np.sin(7 * u) * np.sin(9 * v) + 0.02 * np.sin(13 * u + 3 * v)
        x = side * 33 + 32 * np.cos(u) * np.sin(v) * bump      # demi-largeur d'un hémisphère
        yy = -15 + 80 * np.cos(v) * bump                       # avant-arrière (pôles frontal et occipital)
        z = 25 + 55 * np.sin(u) * np.sin(v) * bump             # haut-bas
        x = np.where(side * x < 2, side * 2, x)                # face interne plane (scissure)
        z = np.where(z < -5, -5 + (z + 5) * 0.3, z)            # base aplatie
        X, Y, Z = x.ravel(), yy.ravel(), z.ravel()
        i, j, k = [], [], []
        for a in range(n_v - 1):
            for b in range(n_u - 1):
                p = a * n_u + b
                i += [p, p + 1]
                j += [p + n_u, p + n_u]
                k += [p + 1, p + n_u + 1]
        meshes.append((X, Y, Z, np.array(i), np.array(j), np.array(k)))
    return meshes


def idw_weights(vertices: np.ndarray, sensors: np.ndarray, power: float = 3.0) -> np.ndarray:
    """Poids d'interpolation [V, C] : chaque sommet est projeté sur la sphère des capteurs."""
    r = np.linalg.norm(sensors, axis=1).mean()
    c = vertices - np.array([0, -15, 25])
    proj = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9) * r
    d = np.linalg.norm(proj[:, None, :] - sensors[None, :, :], axis=2) + 5.0
    w = d ** -power
    return w / w.sum(1, keepdims=True)


def region_summary(Z: np.ndarray, t: np.ndarray, channels: list[str], region: str) -> dict:
    chs, role = REGIONS[region]
    idx = [channels.index(c) for c in chs if c in channels]
    z = Z[:, idx].mean(1)
    k = int(np.argmax(z))
    return {"voies": ", ".join(chs), "rôle": role, "z_max": float(z[k]), "t_max": float(t[k]),
            "part_anormale": float((z > Z_ABNORMAL).mean()), "z": z}


def brain_figure(Z: np.ndarray, t: np.ndarray, channels: list[str], signal: np.ndarray, sig_t: np.ndarray,
                 sig_name: str, seizures=(), region: str | None = None, zmax: float = 5.0) -> go.Figure:
    """Figure animée : cerveau 3D coloré par le score z (en haut) et EEG avec curseur (en bas)."""
    sensors = channel_positions(channels)
    meshes = brain_mesh()
    weights = [idw_weights(np.c_[m[0], m[1], m[2]], sensors) for m in meshes]
    region_chs = set(REGIONS[region][0]) if region else set()

    fig = make_subplots(rows=2, cols=1, specs=[[{"type": "scene"}], [{"type": "xy"}]],
                        row_heights=[0.74, 0.26], vertical_spacing=0.04)
    for (X, Y, Zm, i, j, k), w, name in zip(meshes, weights, ["Hémisphère gauche", "Hémisphère droit"]):
        fig.add_trace(go.Mesh3d(x=X, y=Y, z=Zm, i=i, j=j, k=k, intensity=w @ np.clip(Z[0], 0, zmax),
                                cmin=0, cmax=zmax, colorscale="YlOrRd", name=name, showscale=name.endswith("droit"),
                                colorbar=dict(title="score z", len=0.6, y=0.65),
                                lighting=dict(ambient=0.55, diffuse=0.7, specular=0.15, roughness=0.8),
                                hoverinfo="name"), row=1, col=1)
    # Électrodes
    names = list(ELECTRODES)
    P = np.array([ELECTRODES[n] for n in names])
    in_region = [any(n in c.split("-") for c in region_chs) for n in names]
    fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers+text", text=names,
                               textposition="top center", textfont=dict(size=10),
                               marker=dict(size=[8 if r else 5 for r in in_region],
                                           color=["#1f77b4" if r else "#444" for r in in_region]),
                               name="Électrodes 10-20", hoverinfo="text"), row=1, col=1)
    # Voies bipolaires (segments), mises en avant si dans la région choisie
    for c in channels:
        a, b = c.upper().split("-")
        A, B = np.array(ELECTRODES[a]), np.array(ELECTRODES[b])
        hi = c in region_chs
        fig.add_trace(go.Scatter3d(x=[A[0], B[0]], y=[A[1], B[1]], z=[A[2], B[2]], mode="lines",
                                   line=dict(color="#1f77b4" if hi else "#999", width=6 if hi else 2),
                                   hoverinfo="text", text=c, showlegend=False), row=1, col=1)
    # Nez (repère avant)
    fig.add_trace(go.Cone(x=[0], y=[100], z=[-10], u=[0], v=[14], w=[0], sizemode="absolute", sizeref=12,
                          showscale=False, colorscale=[[0, "#bbb"], [1, "#bbb"]], hoverinfo="skip",
                          name="avant"), row=1, col=1)
    # EEG + curseur
    fig.add_trace(go.Scattergl(x=sig_t, y=signal, mode="lines", line=dict(width=0.7, color="black"),
                               name=sig_name), row=2, col=1)
    lo, hi_ = float(np.min(signal)), float(np.max(signal))
    cursor_idx = len(fig.data)
    fig.add_trace(go.Scatter(x=[t[0], t[0]], y=[lo, hi_], mode="lines", line=dict(color="red", width=2),
                             name="instant affiché"), row=2, col=1)
    for s, e in seizures:
        if e >= sig_t[0] and s <= sig_t[-1]:
            fig.add_vrect(x0=max(s, sig_t[0]), x1=min(e, sig_t[-1]), fillcolor="red", opacity=0.12,
                          line_width=0, row=2, col=1)

    frames = []
    for kk in range(len(t)):
        zk = np.clip(Z[kk], 0, zmax)
        frames.append(go.Frame(name=f"{t[kk]:.0f}",
                               data=[go.Mesh3d(intensity=w @ zk) for w in weights]
                               + [go.Scatter(x=[t[kk], t[kk]], y=[lo, hi_])],
                               traces=[0, 1, cursor_idx]))
    fig.frames = frames
    steps = [dict(method="animate", label=f.name,
                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for f in frames]
    fig.update_layout(
        height=860, margin=dict(l=0, r=0, t=30, b=110), uirevision="brain",
        scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                   aspectmode="data", camera=dict(eye=dict(x=-1.4, y=0.9, z=0.8)), uirevision="brain"),
        xaxis=dict(title="Temps (s)"), yaxis=dict(title="µV"),
        legend=dict(orientation="h", y=1.02),
        updatemenus=[dict(type="buttons", x=0.0, y=-0.08, xanchor="left", yanchor="top", direction="right", buttons=[
            dict(label="▶ Lecture", method="animate",
                 args=[None, dict(frame=dict(duration=250, redraw=True), fromcurrent=True,
                                  transition=dict(duration=0))]),
            dict(label="⏸ Pause", method="animate",
                 args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        sliders=[dict(active=0, steps=steps, x=0.2, y=-0.06, yanchor="top", len=0.8, pad=dict(t=0),
                      currentvalue=dict(prefix="t = ", suffix=" s"))],
    )
    return fig
