"""Blueprint theme: CSS + small HTML/SVG helpers (kept apart from the page logic)."""
import io

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

BG, PANEL, LINE, TEXT, MUTED = "#0A2540", "#08203A", "#2F5C8F", "#E6F0FF", "#9DBFE8"
AMBER, RED, GREEN, ICE = "#FFB547", "#FF6B5E", "#5BE0A3", "#BFE0FF"
LEVELS = {"green": ("Normal", GREEN), "orange": ("À surveiller", AMBER), "red": ("Maintenance requise", RED)}

NOISE = ("url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='200'%3E"
         "%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.8' numOctaves='2' stitchTiles='stitch'/%3E"
         "%3CfeColorMatrix values='0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .9 0'/%3E%3C/filter%3E"
         "%3Crect width='200' height='200' filter='url(%23n)'/%3E%3C/svg%3E\")")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500;700&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background-color:#0A2540;
  background-image: linear-gradient(rgba(127,180,255,.22) 1px,transparent 1px), linear-gradient(90deg,rgba(127,180,255,.22) 1px,transparent 1px),
                    linear-gradient(rgba(127,180,255,.09) 1px,transparent 1px), linear-gradient(90deg,rgba(127,180,255,.09) 1px,transparent 1px);
  background-size:120px 120px,120px 120px,24px 24px,24px 24px; background-attachment:fixed; }
.stApp::before { content:""; position:fixed; inset:0; pointer-events:none; opacity:.10; z-index:0; background-image:__NOISE__; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { position:relative; z-index:1; }
[data-testid="stHeader"] { background:transparent; }
#MainMenu, footer { visibility:hidden; }
.block-container { max-width:1280px; padding:28px 24px 32px; }
.mono { font-family:'IBM Plex Mono',monospace; }
.lbl { font-family:'IBM Plex Mono',monospace; font-size:11px; letter-spacing:.12em; text-transform:uppercase; color:#9DBFE8; margin:0 0 10px; }
.ttl { margin:0; font-size:34px; font-weight:700; letter-spacing:-.01em; color:#E6F0FF; padding:0; }
.rule { border-bottom:1px solid #2F5C8F; margin:6px 0 24px; }
div[class*="st-key-p_"], div[class*="st-key-k_"] { position:relative; border:1px solid #2F5C8F; background:rgba(8,32,58,.8); padding:20px; box-sizing:border-box; }
div[class*="st-key-p_"]::before, div[class*="st-key-k_"]::before, div[class*="st-key-p_"]::after, div[class*="st-key-k_"]::after
  { content:""; position:absolute; width:10px; height:10px; border:2px solid #7FB4FF; }
div[class*="st-key-p_"]::before, div[class*="st-key-k_"]::before { top:-2px; left:-2px; border-right:0; border-bottom:0; }
div[class*="st-key-p_"]::after, div[class*="st-key-k_"]::after { bottom:-2px; right:-2px; border-left:0; border-top:0; }
.st-key-p_input, .st-key-p_schema, .st-key-p_result { min-height:600px; }
[data-testid="stWidgetLabel"] p { font-family:'IBM Plex Mono',monospace !important; font-size:11px !important; letter-spacing:.12em; text-transform:uppercase; color:#9DBFE8 !important; }
div[data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] { background:#0A2540 !important; border:1px solid #2F5C8F !important; border-radius:0 !important; min-height:44px; font-family:'IBM Plex Mono',monospace; }
.stButton > button { background:#FFB547; color:#0A2540; border:0; border-radius:0; min-height:48px; font:700 14px 'IBM Plex Mono',monospace; letter-spacing:.1em; text-transform:uppercase; }
.stButton > button:hover { background:#FFC56E; color:#0A2540; border:0; }
.st-key-nav { display:flex; justify-content:flex-end; }
.st-key-nav [data-testid="stButtonGroup"] { gap:6px; }
.st-key-nav button { border-radius:0; border:1px solid transparent; background:transparent; min-height:40px; padding:8px 16px; }
.st-key-nav button p { font:13px 'IBM Plex Mono',monospace !important; letter-spacing:.08em; text-transform:uppercase; color:#9DBFE8; }
.st-key-nav button[data-testid="stBaseButton-segmented_controlActive"] { background:#BFE0FF; border-color:#BFE0FF; }
.st-key-nav button[data-testid="stBaseButton-segmented_controlActive"] p { color:#0A2540 !important; font-weight:700; }
.kv { margin:0; font-size:40px; font-weight:700; line-height:1; color:#E6F0FF; }
.ku { font-size:15px; font-weight:400; color:#9DBFE8; margin-left:6px; }
.foot { display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px; border:1px solid #2F5C8F; padding:10px 14px; margin-top:24px;
  font:11px 'IBM Plex Mono',monospace; letter-spacing:.08em; text-transform:uppercase; color:#9DBFE8; background:rgba(8,32,58,.8); }
</style>
""".replace("__NOISE__", NOISE)


def kpi(label: str, value: str, unit: str = "") -> str:
    return f'<p class="lbl">{label}</p><p class="kv">{value}<span class="mono ku">{unit}</span></p>'


def _trend(values, x0: float, y0: float, w: float, h: float, stroke: str) -> str:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    y = np.full(len(v), y0 + h / 2) if hi == lo else y0 + h - (v - lo) / (hi - lo) * h
    x = np.linspace(x0, x0 + w, len(v))
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    return f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="2"/>'


def schematic_svg(t24_values=(), p30_values=()) -> str:
    """Standalone SVG (engine schematic + two trend lines), shown with st.image (st.html strips <svg>)."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 340" width="640" height="340">
<g fill="none" stroke="#BFE0FF" stroke-width="1.5">
<path d="M70 80 Q300 40 570 92 L570 168 Q300 220 70 180 Z"/><path d="M70 80 L40 130 L70 180"/><path d="M570 92 L610 112 L610 148 L570 168"/>
<line x1="20" y1="130" x2="630" y2="130" stroke-dasharray="10 6" stroke="#7FB4FF" stroke-width="1"/>
<g stroke-width="1"><line x1="110" y1="82" x2="110" y2="178"/><line x1="120" y1="84" x2="120" y2="176"/><line x1="200" y1="92" x2="200" y2="168"/><line x1="215" y1="93" x2="215" y2="167"/><line x1="230" y1="94" x2="230" y2="166"/><line x1="320" y1="100" x2="320" y2="160"/><line x1="335" y1="101" x2="335" y2="159"/><line x1="440" y1="104" x2="440" y2="156"/><line x1="455" y1="105" x2="455" y2="155"/><line x1="500" y1="106" x2="500" y2="154"/></g>
<rect x="355" y="106" width="70" height="48" stroke-dasharray="4 3"/></g>
<g stroke="#FFB547" stroke-width="1"><line x1="170" y1="86" x2="170" y2="30"/><line x1="280" y1="97" x2="280" y2="30"/><line x1="390" y1="106" x2="390" y2="226"/><line x1="480" y1="106" x2="480" y2="226"/></g>
<g font-family="monospace" font-size="11" fill="#E6F0FF"><text x="130" y="22">sensor_2 · T24</text><text x="240" y="22">sensor_3 · T30</text><text x="330" y="244">sensor_7 · P30</text><text x="440" y="244">sensor_4 · T50</text></g>
<g fill="#FFB547"><circle cx="170" cy="86" r="4"/><circle cx="280" cy="97" r="4"/><circle cx="390" cy="154" r="4"/><circle cx="480" cy="154" r="4"/></g>
<g font-family="monospace" font-size="10" fill="#9DBFE8"><text x="44" y="124">FAN</text><text x="190" y="124">LPC</text><text x="300" y="124">HPC</text><text x="365" y="124">COMB</text><text x="460" y="124">TURB</text></g>
<line x1="0" y1="262" x2="640" y2="262" stroke="#2F5C8F" stroke-dasharray="3 4"/>
<g font-family="monospace" font-size="10" fill="#9DBFE8" letter-spacing="1"><text x="0" y="282">T24 · TENDANCE 60 CYCLES</text><text x="340" y="282">P30 · TENDANCE 60 CYCLES</text></g>
{_trend(t24_values, 0, 292, 290, 40, "#FFB547")}{_trend(p30_values, 340, 292, 290, 40, "#BFE0FF")}
</svg>"""


def paragraphs_html(paragraphs: list[str]) -> str:
    return "".join(f'<p style="margin:0 0 14px;font-size:15px;line-height:1.6;color:#E6F0FF">{p}</p>' for p in paragraphs)


def result_html(res: dict | None, err: str | None) -> str:
    if res is None:
        label, color, rul, prob, left = ("En attente" if not err else "Indisponible"), MUTED, "—", "—", None
    else:
        label, color = LEVELS[res["risk_level"]]
        rul, prob = f'{res["rul_cycles"]:.0f}', f'{res["failure_probability"] * 100:.0f}'
        left = min(res["rul_cycles"], 125) / 125 * 100
    marker = (f'<span style="position:absolute;left:{left:.1f}%;top:-6px;width:2px;height:26px;background:#fff"></span>'
              if left is not None else "")
    note = ""
    if err:
        note = f'<p class="mono" style="font-size:12px;color:{RED};line-height:1.5">{err}</p>'
    elif res and "warning" in res:
        note = (f'<p class="mono" style="font-size:12px;color:{AMBER};line-height:1.5">'
                "Moins de 30 cycles fournis : prédiction moins fiable.</p>")
    return f"""
<p class="lbl">03 · Résultat</p>
<div style="display:flex;align-items:center;gap:12px;border:2px solid {color};padding:12px 14px;margin-bottom:22px">
<span style="width:14px;height:14px;background:{color};display:block;flex:none"></span>
<span style="font-size:20px;font-weight:700;letter-spacing:.02em;text-transform:uppercase;color:#E6F0FF">{label}</span></div>
<p class="lbl" style="margin:0 0 4px">Durée de vie restante prédite</p>
<p style="margin:0;font-size:64px;font-weight:700;line-height:1;color:#E6F0FF">{rul} <span class="mono" style="font-size:16px;font-weight:400;color:#9DBFE8">cycles</span></p>
<div style="position:relative;height:14px;margin-top:16px;display:flex"><span style="width:24%;background:{RED}"></span><span style="width:24%;background:{AMBER}"></span><span style="flex:1;background:{GREEN}"></span>{marker}</div>
<div class="mono" style="display:flex;justify-content:space-between;font-size:11px;color:#9DBFE8;margin:6px 0 22px"><span>0</span><span>30</span><span>60</span><span>125</span></div>
<div style="border-top:1px dashed #2F5C8F;padding-top:16px"><p class="lbl" style="margin:0 0 4px">Probabilité de panne (30 prochains cycles)</p>
<p style="margin:0;font-size:36px;font-weight:700;color:#E6F0FF">{prob}<span class="mono" style="font-size:18px">%</span></p></div>
{note}
<p class="mono" style="margin:22px 0 0;font-size:11px;line-height:1.6;color:#9DBFE8">Outil d'aide à la décision : la décision finale revient au technicien de maintenance.</p>"""


def bp_fig(w: float = 6, h: float = 3):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=LINE, alpha=.45, linewidth=.5, linestyle=":")
    return fig, ax


def show(fig) -> None:
    """Render a matplotlib figure with a transparent background."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
    plt.close(fig)
    st.image(buf)