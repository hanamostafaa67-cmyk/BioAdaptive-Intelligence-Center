from base64 import b64encode
from calendar import monthrange
from datetime import date
import math
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Project paths and visual constants
# -----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "models" / "louvre_model_bundle.pkl"
DATA_PATH = BASE / "data" / "louvre_dataset.csv"
ASSET_DIR = BASE / "assets"
REPORTS_DIR = BASE / "reports"
STRICT_COMPARISON_PATH = REPORTS_DIR / "louvre_model_comparison_strict.csv"
STRICT_CONFUSION_MATRIX_PATH = REPORTS_DIR / "louvre_confusion_matrix_strict.png"
STRICT_SUMMARY_PATH = REPORTS_DIR / "louvre_strict_validation_summary.md"

FINAL_MODEL_NAME = "Random Forest"
FINAL_VALIDATION_NAME = "Strict unseen-days holdout"
FINAL_ACCURACY = 198 / 202
FINAL_WEIGHTED_F1 = 0.9800960594780707
FINAL_PRECISION = 0.9808732100705978
FINAL_RECALL = 198 / 202
FINAL_MODEL_INPUTS = [
    "month", "day", "day_of_year", "day_sin", "day_cos", "hour",
    "orientation_code", "sun_altitude", "sun_azimuth", "radiation",
    "daylight", "outdoor_temperature", "panel_row", "panel_column",
]
DERIVED_EDA_INDICATORS = [
    "solar_score", "heat_risk", "glare_risk", "west_afternoon_risk", "summer_risk",
]

ANGLE_IMAGES = {
    15: ASSET_DIR / "louvre_15.png",
    35: ASSET_DIR / "louvre_35.png",
    60: ASSET_DIR / "louvre_60.png",
    80: ASSET_DIR / "louvre_80.png",
}
MOTION_GIF = ASSET_DIR / "louvre_motion.gif"
BUILDING_APPLICATION_IMAGES = [
    (
        ASSET_DIR / "building_application_01.png",
        "Applied adaptive facade",
        "The louvre system is shown as a continuous environmental skin over the glazed research center facade.",
    ),
    (
        ASSET_DIR / "building_application_02.png",
        "Close-up facade performance",
        "The vertical louvres form a solar-control layer that can shift between open, balanced, shaded, and closed states.",
    ),
]

SCENARIO_PRESETS = {
    "Morning Open": {
        "month": 6,
        "day": 8,
        "hour": 9,
        "orientation_code": 3,
        "radiation": 300.0,
        "daylight": 300.0,
        "outdoor_temperature": 24.0,
        "sun_altitude": 60.0,
        "sun_azimuth": 180.0,
        "panel_row": 3,
        "panel_column": 10,
    },
    "Balanced Daylight": {
        "month": 4,
        "day": 16,
        "hour": 10,
        "orientation_code": 1,
        "radiation": 450.0,
        "daylight": 500.0,
        "outdoor_temperature": 26.0,
        "sun_altitude": 45.0,
        "sun_azimuth": 120.0,
        "panel_row": 3,
        "panel_column": 10,
    },
    "Midday Shade": {
        "month": 6,
        "day": 21,
        "hour": 12,
        "orientation_code": 2,
        "radiation": 700.0,
        "daylight": 800.0,
        "outdoor_temperature": 35.0,
        "sun_altitude": 60.0,
        "sun_azimuth": 180.0,
        "panel_row": 3,
        "panel_column": 10,
    },
    "West Afternoon Closed": {
        "month": 6,
        "day": 27,
        "hour": 14,
        "orientation_code": 3,
        "radiation": 900.0,
        "daylight": 950.0,
        "outdoor_temperature": 38.0,
        "sun_altitude": 60.0,
        "sun_azimuth": 180.0,
        "panel_row": 3,
        "panel_column": 10,
    },
}

COLORS = {
    "background": "#101714",
    "panel": "#17211d",
    "panel_light": "#1d2924",
    "cream": "#f2ecdf",
    "muted": "#aab5ae",
    "green": "#789b7c",
    "green_dark": "#253e32",
    "terracotta": "#c55f45",
    "gold": "#d8aa62",
    "grid": "rgba(242, 236, 223, 0.10)",
}


st.set_page_config(
    page_title="Adaptive Louvre Intelligence",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# -----------------------------------------------------------------------------
# Data and model helpers
# -----------------------------------------------------------------------------
@st.cache_resource
def load_model_bundle():
    """Load the trained bundle once and reuse it after each slider change."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    """Read the Grasshopper CSV without changing any column names."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_strict_comparison():
    """Load the no-solar-score unseen-days comparison used for presentation."""
    if not STRICT_COMPARISON_PATH.exists():
        return pd.DataFrame()
    comparison = pd.read_csv(STRICT_COMPARISON_PATH)
    return comparison[
        (comparison["feature_set"] == "strict_no_solar_score")
        & (comparison["evaluation"] == "unseen_days_holdout")
    ].copy()


@st.cache_data
def file_as_data_uri(path):
    """Convert a local image to a data URI for the custom HTML hero."""
    suffix = path.suffix.lower()
    mime_type = "image/gif" if suffix == ".gif" else "image/png"
    encoded = b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def prepare_input_row(values, features):
    """Create the same engineered features used by training and the API."""
    row = values.copy()
    month = int(row["month"])
    row["day"] = max(1, min(int(row["day"]), monthrange(2025, month)[1]))
    row["day_of_year"] = date(2025, month, row["day"]).timetuple().tm_yday
    row["day_sin"] = math.sin(2 * math.pi * row["day_of_year"] / 365)
    row["day_cos"] = math.cos(2 * math.pi * row["day_of_year"] / 365)
    row["solar_score"] = row["radiation"] + row["outdoor_temperature"] * 8
    row["heat_risk"] = row["radiation"] * 0.6 + row["outdoor_temperature"] * 10
    row["glare_risk"] = 1 if row["daylight"] > 800 else 0
    row["west_afternoon_risk"] = int(
        row["orientation_code"] == 3 and row["hour"] >= 13
    )
    row["summer_risk"] = int(row["month"] in [5, 6, 7, 8, 9])
    return pd.DataFrame([row])[features]


def explain_prediction(values, mode):
    """Describe the predicted facade response in plain architectural language."""
    mode_text = {
        "open": "The facade stays open to preserve views and useful daylight.",
        "balanced": "The facade takes a balanced position between daylight access and solar control.",
        "shaded": "The louvres increase shading while keeping the envelope visually permeable.",
        "closed": "The facade moves toward its most protective state to limit heat and glare.",
    }.get(mode, "The facade selects a balanced environmental response.")

    signals = []
    if values["radiation"] >= 750:
        signals.append("high solar radiation")
    elif values["radiation"] <= 250:
        signals.append("low solar radiation")
    if values["daylight"] > 800:
        signals.append("elevated daylight and glare potential")
    elif values["daylight"] < 300:
        signals.append("limited available daylight")
    if values["outdoor_temperature"] >= 35:
        signals.append("high outdoor temperature")
    if values["orientation_code"] == 3 and values["hour"] >= 13:
        signals.append("west-facing afternoon exposure")

    if signals:
        return mode_text + " Key signals include " + ", ".join(signals) + "."
    return mode_text + " The current environmental inputs sit within a moderate operating range."


def apply_plotly_theme(fig, height=430):
    """Apply one consistent dark presentation style to every chart."""
    fig.update_layout(
        height=height,
        paper_bgcolor=COLORS["panel"],
        plot_bgcolor=COLORS["panel"],
        font=dict(color=COLORS["cream"], family="Arial"),
        title_font=dict(size=18, color=COLORS["cream"]),
        margin=dict(l=40, r=24, t=70, b=45),
        hoverlabel=dict(
            bgcolor=COLORS["cream"],
            bordercolor=COLORS["terracotta"],
            font_color=COLORS["background"],
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
    return fig


def metric_card(label, value, detail, accent="green"):
    """Render one custom result card."""
    st.markdown(
        f"""
        <div class="result-card {accent}">
            <div class="result-label">{label}</div>
            <div class="result-value">{value}</div>
            <div class="result-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(kicker, title, text=""):
    """Create a consistent architectural section heading."""
    st.markdown(
        f"""
        <div class="section-heading">
            <div class="section-kicker">{kicker}</div>
            <h2>{title}</h2>
            <p>{text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_preset(preset_name):
    """Copy one presentation scenario into the live slider session values."""
    for key, value in SCENARIO_PRESETS[preset_name].items():
        st.session_state[key] = value
    st.session_state["active_preset"] = preset_name


# -----------------------------------------------------------------------------
# Custom page styling
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        :root {{
            --bg: {COLORS['background']};
            --panel: {COLORS['panel']};
            --panel-light: {COLORS['panel_light']};
            --cream: {COLORS['cream']};
            --muted: {COLORS['muted']};
            --green: {COLORS['green']};
            --terra: {COLORS['terracotta']};
            --gold: {COLORS['gold']};
        }}

        .stApp {{
            background:
                radial-gradient(circle at 88% 2%, rgba(197, 95, 69, 0.11), transparent 28rem),
                linear-gradient(180deg, #101714 0%, #0d1310 100%);
            color: var(--cream);
        }}

        [data-testid="stHeader"] {{ background: rgba(16, 23, 20, 0.82); }}
        [data-testid="stToolbar"] {{ visibility: hidden; }}
        [data-testid="stAppViewContainer"] > .main {{ background: transparent; }}
        .block-container {{ max-width: 1500px; padding: 2.2rem 3rem 5rem; }}
        h1, h2, h3, p, label, .stMarkdown {{ color: var(--cream); }}

        .hero {{
            position: relative;
            min-height: 480px;
            border: 1px solid rgba(242, 236, 223, 0.16);
            border-radius: 28px;
            overflow: hidden;
            background: #18211e;
            margin-bottom: 2rem;
            box-shadow: 0 28px 80px rgba(0, 0, 0, 0.28);
        }}
        .hero img {{ width: 100%; height: 480px; object-fit: cover; display: block; }}
        .hero-overlay {{
            position: absolute; inset: 0;
            background: linear-gradient(90deg, rgba(12,18,15,.96) 0%, rgba(12,18,15,.80) 38%, rgba(12,18,15,.12) 76%);
        }}
        .hero-copy {{ position: absolute; inset: 0; padding: 3.5rem; display: flex; flex-direction: column; justify-content: center; max-width: 690px; }}
        .eyebrow, .section-kicker {{ color: var(--terra); font-size: .76rem; font-weight: 800; letter-spacing: .18em; text-transform: uppercase; }}
        .hero h1 {{ font-family: Georgia, serif; font-size: clamp(3rem, 5vw, 5.5rem); font-weight: 500; line-height: .98; margin: .8rem 0 1.3rem; letter-spacing: -.045em; }}
        .hero p {{ color: #d6d9d3; max-width: 600px; font-size: 1.03rem; line-height: 1.75; }}
        .hero-meta {{ display: flex; gap: 2rem; margin-top: 1.5rem; color: var(--muted); font-size: .76rem; letter-spacing: .12em; text-transform: uppercase; }}
        .live-dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--terra); margin-right: 8px; box-shadow: 0 0 0 6px rgba(197,95,69,.13); }}

        .section-heading {{ margin: 2.2rem 0 1.2rem; }}
        .section-heading h2 {{ font-family: Georgia, serif; font-size: 2.2rem; font-weight: 500; margin: .3rem 0; }}
        .section-heading p {{ color: var(--muted); margin: 0; max-width: 780px; line-height: 1.65; }}

        .story-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 1rem 0 2.3rem; }}
        .story-grid.three {{ grid-template-columns: repeat(3, 1fr); }}
        .story-card {{ min-height: 210px; padding: 1.7rem; border-radius: 20px; background: linear-gradient(145deg, rgba(29,41,36,.98), rgba(20,30,26,.98)); border: 1px solid rgba(242,236,223,.11); }}
        .story-card.problem {{ border-top: 3px solid var(--terra); }}
        .story-card.response {{ border-top: 3px solid var(--green); }}
        .story-card .card-number {{ color: var(--muted); font-size: .7rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }}
        .story-card h3 {{ font-family: Georgia, serif; font-size: 1.65rem; font-weight: 500; margin: .65rem 0; }}
        .story-card p {{ color: var(--muted); line-height: 1.7; margin: 0; }}
        .idea-panel {{ display: grid; grid-template-columns: 1.35fr .65fr; gap: 1rem; margin-bottom: 2.4rem; }}
        .idea-copy, .model-note {{ padding: 1.7rem; border-radius: 20px; border: 1px solid rgba(242,236,223,.11); }}
        .idea-copy {{ background: linear-gradient(135deg, rgba(37,62,50,.95), rgba(23,33,29,.98)); }}
        .model-note {{ background: rgba(197,95,69,.09); border-color: rgba(197,95,69,.25); }}
        .idea-copy h3, .model-note h3 {{ font-family: Georgia, serif; font-size: 1.45rem; font-weight: 500; margin: 0 0 .65rem; }}
        .idea-copy p, .model-note p {{ color: var(--muted); line-height: 1.7; margin: 0; }}
        .application-caption {{ padding: .95rem .2rem .2rem; }}
        .application-caption strong {{ display: block; color: var(--cream); font-family: Georgia, serif; font-size: 1.25rem; font-weight: 500; margin-bottom: .3rem; }}
        .application-caption span {{ color: var(--muted); font-size: .84rem; line-height: 1.55; }}
        .application-note {{ margin: 1.2rem 0 2.4rem; padding: 1.35rem 1.5rem; border-radius: 16px; background: linear-gradient(120deg, rgba(120,155,124,.13), rgba(197,95,69,.08)); border: 1px solid rgba(120,155,124,.25); color: #dce2dc; line-height: 1.7; }}
        .hero-badges {{ display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.4rem; }}
        .hero-badge {{ padding: .42rem .72rem; border-radius: 999px; border: 1px solid rgba(242,236,223,.20); background: rgba(16,23,20,.58); color: var(--cream); font-size: .7rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }}

        .scenario-intro {{ display: flex; justify-content: space-between; align-items: end; gap: 1rem; margin: 1.5rem 0 .7rem; }}
        .scenario-intro h3 {{ margin: 0; font-family: Georgia, serif; font-weight: 500; }}
        .scenario-intro span {{ color: var(--muted); font-size: .82rem; }}
        div[data-testid="stButton"] > button {{ min-height: 62px; width: 100%; border: 1px solid rgba(242,236,223,.14); border-radius: 13px; background: linear-gradient(145deg, rgba(29,41,36,.98), rgba(20,30,26,.98)); color: var(--cream); font-weight: 700; line-height: 1.25; transition: all .2s ease; }}
        div[data-testid="stButton"] > button:hover {{ border-color: var(--terra); color: var(--cream); transform: translateY(-2px); box-shadow: 0 10px 24px rgba(0,0,0,.2); }}
        div[data-testid="stButton"] > button:focus {{ border-color: var(--terra); color: var(--cream); }}
        .active-scenario {{ margin: .8rem 0 1.5rem; padding: .75rem 1rem; border-radius: 10px; background: rgba(197,95,69,.09); border: 1px solid rgba(197,95,69,.22); color: #d8ddd8; font-size: .82rem; }}
        .status-strip {{ display: flex; flex-wrap: wrap; gap: .55rem; margin: .8rem 0 1.35rem; }}
        .status-badge {{ display: inline-flex; align-items: center; gap: .45rem; padding: .48rem .72rem; border-radius: 999px; background: rgba(120,155,124,.11); border: 1px solid rgba(120,155,124,.27); color: #dce5dc; font-size: .72rem; font-weight: 700; }}
        .status-badge::before {{ content: ''; width: 7px; height: 7px; border-radius: 50%; background: #91bc95; box-shadow: 0 0 0 4px rgba(145,188,149,.10); }}

        .stTabs [data-baseweb="tab-list"] {{ gap: .35rem; background: var(--panel); padding: .45rem; border-radius: 14px; border: 1px solid rgba(242,236,223,.10); }}
        .stTabs [data-baseweb="tab"] {{ height: 46px; padding: 0 1.35rem; border-radius: 10px; color: #c4cec7 !important; font-weight: 700; }}
        .stTabs [data-baseweb="tab"] * {{ color: #c4cec7 !important; }}
        .stTabs [aria-selected="true"] {{ background: #a94f3b !important; color: #fffaf0 !important; box-shadow: 0 6px 18px rgba(0,0,0,.22); }}
        .stTabs [aria-selected="true"] * {{ color: #fffaf0 !important; }}
        .stTabs [data-baseweb="tab"]:hover {{ background: rgba(242,236,223,.07); }}
        .stTabs [data-baseweb="tab-highlight"] {{ display: none; }}
        .stTabs [data-baseweb="tab-border"] {{ display: none; }}

        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: linear-gradient(145deg, rgba(29,41,36,.98), rgba(20,30,26,.98));
            border: 1px solid rgba(242,236,223,.11) !important;
            border-radius: 20px;
            padding: .45rem;
            box-shadow: 0 18px 45px rgba(0,0,0,.16);
        }}
        [data-testid="stExpander"] {{ background: rgba(242,236,223,.035); border-color: rgba(242,236,223,.12); border-radius: 12px; }}
        [data-testid="stSlider"] [role="slider"] {{ background-color: var(--terra); border-color: var(--cream); }}
        [data-baseweb="slider"] > div > div {{ background-color: var(--terra) !important; }}

        .image-label {{ display: flex; justify-content: space-between; align-items: center; margin: .1rem .2rem .8rem; }}
        .image-label strong {{ font-family: Georgia, serif; font-size: 1.25rem; font-weight: 500; }}
        .angle-chip {{ background: var(--terra); color: white; padding: .35rem .7rem; border-radius: 999px; font-size: .76rem; font-weight: 800; }}
        [data-testid="stImage"] img {{ border-radius: 12px; }}

        .result-card {{ position: relative; overflow: hidden; min-height: 116px; padding: 1.25rem 1.35rem; background: rgba(242,236,223,.045); border: 1px solid rgba(242,236,223,.10); border-radius: 16px; margin-bottom: .72rem; }}
        .result-card::before {{ content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--green); }}
        .result-card.terra::before {{ background: var(--terra); }}
        .result-card.gold::before {{ background: var(--gold); }}
        .result-label {{ color: var(--muted); text-transform: uppercase; letter-spacing: .14em; font-size: .68rem; font-weight: 800; }}
        .result-value {{ color: var(--cream); font-family: Georgia, serif; font-size: 2.25rem; line-height: 1.1; margin: .3rem 0; }}
        .result-detail {{ color: var(--muted); font-size: .78rem; }}
        .explanation {{ background: linear-gradient(120deg, rgba(120,155,124,.14), rgba(197,95,69,.08)); border: 1px solid rgba(120,155,124,.28); border-radius: 16px; padding: 1.3rem 1.5rem; color: #dce2dc; line-height: 1.7; margin-top: 1rem; }}
        .explanation b {{ color: var(--cream); }}

        .stat-strip {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin: 1rem 0 1.5rem; }}
        .stat-box {{ background: var(--panel); border: 1px solid rgba(242,236,223,.10); border-radius: 14px; padding: 1rem 1.2rem; }}
        .stat-box span {{ color: var(--muted); font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; }}
        .stat-box strong {{ display: block; color: var(--cream); font-family: Georgia, serif; font-size: 1.8rem; margin-top: .15rem; }}

        .column-list {{ background: var(--panel); border: 1px solid rgba(242,236,223,.1); border-radius: 16px; padding: 1.2rem 1.3rem; min-height: 180px; }}
        .column-list h4 {{ color: var(--terra); margin: 0 0 .8rem; }}
        .pill {{ display: inline-block; padding: .38rem .65rem; margin: .22rem .12rem; border-radius: 7px; background: rgba(120,155,124,.13); border: 1px solid rgba(120,155,124,.24); color: #dce5dc; font-family: monospace; font-size: .78rem; }}
        .pill.target {{ background: rgba(197,95,69,.12); border-color: rgba(197,95,69,.28); }}

        .workflow {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: .45rem; align-items: stretch; margin: 1.3rem 0 2rem; }}
        .workflow-step {{ min-height: 166px; padding: 1rem .8rem; border-radius: 14px; background: var(--panel); border: 1px solid rgba(242,236,223,.10); display: flex; flex-direction: column; justify-content: space-between; }}
        .workflow-step .number {{ color: var(--terra); font-size: .68rem; letter-spacing: .15em; font-weight: 800; }}
        .workflow-step strong {{ font-size: .88rem; line-height: 1.35; }}
        .workflow-step small {{ color: var(--muted); font-size: .7rem; line-height: 1.45; margin-top: .7rem; }}
        .workflow-arrow {{ color: var(--green); text-align: center; margin: auto; font-size: 1.3rem; }}
        .note-card {{ padding: 1.35rem 1.5rem; border-left: 4px solid var(--terra); background: rgba(197,95,69,.08); border-radius: 0 14px 14px 0; color: #d8ddd8; line-height: 1.7; }}
        .selected-model-card {{ margin: 1rem 0 1.4rem; padding: 1.4rem 1.6rem; border: 1px solid rgba(216,170,98,.72); border-left: 6px solid var(--gold); border-radius: 8px; background: rgba(216,170,98,.10); color: var(--cream); line-height: 1.65; }}
        .selected-model-card span {{ display: block; color: var(--gold); font-size: .76rem; font-weight: 800; letter-spacing: 0; text-transform: uppercase; }}
        .selected-model-card strong {{ display: block; margin: .2rem 0 .35rem; font-family: Georgia, serif; font-size: 1.75rem; font-weight: 500; }}
        .state-caption {{ margin-top: -.35rem; padding: .9rem .2rem .15rem; }}
        .state-caption strong {{ display: block; font-family: Georgia, serif; font-size: 1.35rem; font-weight: 500; }}
        .state-caption span {{ color: var(--muted); font-size: .8rem; }}
        .orientation-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .75rem; margin: 1rem 0 1.4rem; }}
        .orientation-card {{ min-height: 220px; padding: 1.35rem; border-radius: 16px; background: linear-gradient(155deg, rgba(29,41,36,.98), rgba(18,27,23,.98)); border: 1px solid rgba(242,236,223,.10); position: relative; overflow: hidden; }}
        .orientation-card::before {{ content: ''; position: absolute; left: 0; right: 0; top: 0; height: 3px; background: var(--green); }}
        .orientation-card:nth-child(2)::before {{ background: var(--gold); }}
        .orientation-card:nth-child(3)::before, .orientation-card:nth-child(4)::before {{ background: var(--terra); }}
        .orientation-name {{ color: var(--muted); font-size: .68rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }}
        .orientation-arrow {{ color: var(--terra); font-size: 1.1rem; margin: .55rem 0; }}
        .orientation-state {{ font-family: Georgia, serif; font-size: 1.5rem; color: var(--cream); }}
        .orientation-card p {{ color: var(--muted); font-size: .82rem; line-height: 1.6; margin: .65rem 0 0; }}
        .logic-line {{ display: flex; gap: .55rem; align-items: center; color: var(--muted); font-size: .76rem; margin-top: .8rem; }}
        .logic-line b {{ color: var(--cream); }}

        .learning-path {{ display: flex; flex-direction: column; gap: .75rem; margin: 1.2rem 0 1.8rem; }}
        .learning-block {{ display: grid; grid-template-columns: 72px 1fr; gap: 1rem; align-items: stretch; }}
        .learning-index {{ display: flex; align-items: center; justify-content: center; border-radius: 16px; background: var(--terra); color: #fffaf0; font-family: Georgia, serif; font-size: 1.65rem; }}
        .learning-content {{ padding: 1.35rem 1.5rem; border-radius: 16px; background: linear-gradient(145deg, rgba(29,41,36,.98), rgba(20,30,26,.98)); border: 1px solid rgba(242,236,223,.10); }}
        .learning-content h3 {{ font-family: Georgia, serif; font-size: 1.35rem; font-weight: 500; margin: 0 0 .45rem; }}
        .learning-content p {{ color: var(--muted); line-height: 1.65; margin: 0; }}
        .learning-tags {{ display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .8rem; }}
        .learning-tag {{ padding: .32rem .55rem; border-radius: 6px; background: rgba(120,155,124,.13); border: 1px solid rgba(120,155,124,.22); color: #dce5dc; font-family: monospace; font-size: .72rem; }}
        .learning-tag.target {{ background: rgba(197,95,69,.12); border-color: rgba(197,95,69,.25); }}
        .learning-connector {{ width: 2px; height: 22px; margin: -.15rem 0 -.15rem 35px; background: linear-gradient(var(--terra), var(--green)); opacity: .7; }}
        .learning-result {{ padding: 1.6rem; border-radius: 18px; background: linear-gradient(115deg, rgba(37,62,50,.95), rgba(197,95,69,.15)); border: 1px solid rgba(120,155,124,.28); text-align: center; }}
        .learning-result strong {{ display: block; font-family: Georgia, serif; font-size: 1.55rem; font-weight: 500; }}
        .learning-result span {{ color: var(--muted); font-size: .84rem; }}
        .system-card {{ padding: .9rem 1rem; border-radius: 12px; background: rgba(242,236,223,.045); border: 1px solid rgba(242,236,223,.1); margin-bottom: .65rem; }}
        .system-card span {{ display: block; color: var(--muted); font-size: .65rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }}
        .system-card strong {{ display: block; color: var(--cream); font-size: .86rem; margin-top: .25rem; overflow-wrap: anywhere; }}
        .status-active {{ color: #9bc69f !important; }}
        .chart-caption {{ color: var(--muted); font-size: .78rem; line-height: 1.55; margin: -.45rem .2rem 1rem; }}
        .impact-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin-top: 1.4rem; position: relative; z-index: 1; }}
        .impact-card {{ padding: 1.1rem; border-radius: 13px; background: rgba(16,23,20,.48); border: 1px solid rgba(242,236,223,.12); }}
        .impact-card strong {{ display: block; color: var(--cream); margin-bottom: .35rem; }}
        .impact-card span {{ color: var(--muted); font-size: .78rem; line-height: 1.5; }}
        .final-summary {{ margin-top: 3rem; padding: 2.4rem 2.6rem; border-radius: 24px; background: linear-gradient(115deg, rgba(37,62,50,.92), rgba(197,95,69,.16)); border: 1px solid rgba(120,155,124,.28); position: relative; overflow: hidden; }}
        .final-summary::after {{ content: '15 / 35 / 60 / 80'; position: absolute; right: 2rem; bottom: -.5rem; color: rgba(242,236,223,.055); font-family: Georgia, serif; font-size: 4.5rem; white-space: nowrap; }}
        .final-summary h2 {{ font-family: Georgia, serif; font-size: 2.1rem; font-weight: 500; margin: .45rem 0 .7rem; }}
        .final-summary p {{ color: #d7ddd7; max-width: 820px; line-height: 1.75; margin: 0; position: relative; z-index: 1; }}

        [data-testid="stDataFrame"] {{ border: 1px solid rgba(242,236,223,.12); border-radius: 14px; overflow: hidden; }}
        hr {{ border-color: rgba(242,236,223,.10); }}

        @media (max-width: 900px) {{
            .block-container {{ padding: 1.2rem; }}
            .hero, .hero img {{ min-height: 520px; height: 520px; }}
            .hero-copy {{ padding: 2rem; }}
            .hero h1 {{ font-size: 3.2rem; }}
            .workflow {{ grid-template-columns: 1fr; }}
            .workflow-arrow {{ transform: rotate(90deg); }}
            .stat-strip {{ grid-template-columns: 1fr; }}
            .story-grid {{ grid-template-columns: 1fr; }}
            .story-grid.three, .idea-panel, .orientation-strip, .impact-grid {{ grid-template-columns: 1fr; }}
            .learning-block {{ grid-template-columns: 52px 1fr; }}
            .learning-connector {{ margin-left: 25px; }}
            .final-summary {{ padding: 1.7rem; }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Validate project files and load the saved model
# -----------------------------------------------------------------------------
required_files = [MODEL_PATH, DATA_PATH, MOTION_GIF, *ANGLE_IMAGES.values()]
missing_files = [path for path in required_files if not path.exists()]
if missing_files:
    st.error("The dashboard cannot start because these project files are missing:")
    for path in missing_files:
        st.code(str(path))
    st.stop()

bundle = load_model_bundle()
df = load_dataset()
model = bundle["model"]
features = bundle["features"]
angle_map = bundle["angle_map"]
openness_map = bundle["openness_map"]
selected_model_name = FINAL_MODEL_NAME

slider_defaults = {
    "month": int(df["month"].median()),
    "day": int(df["day"].median()),
    "hour": int(df["hour"].median()),
    "orientation_code": int(df["orientation_code"].median()),
    "radiation": float(df["radiation"].median()),
    "daylight": float(df["daylight"].median()),
    "outdoor_temperature": float(df["outdoor_temperature"].median()),
    "sun_altitude": float(df["sun_altitude"].median()),
    "sun_azimuth": float(df["sun_azimuth"].median()),
    "panel_row": int(df["panel_row"].median()),
    "panel_column": int(df["panel_column"].median()),
}
for slider_key, default_value in slider_defaults.items():
    if slider_key not in st.session_state:
        st.session_state[slider_key] = default_value


# -----------------------------------------------------------------------------
# Hero
# -----------------------------------------------------------------------------
hero_gif = file_as_data_uri(MOTION_GIF)
st.markdown(
    f"""
    <div class="hero">
        <img src="{hero_gif}" alt="Grasshopper louvre movement study">
        <div class="hero-overlay"></div>
        <div class="hero-copy">
            <div class="eyebrow">00 / Adaptive Agricultural Research Center</div>
            <h1>Adaptive Louvre Facade Intelligence</h1>
            <p>A supervised machine learning workflow for solar control, daylight balance, and thermal comfort in an Adaptive Agricultural Research Center.</p>
            <div class="hero-badges">
                <span class="hero-badge">El Minya, Upper Egypt | Hot-dry climate | Adaptive facade response</span>
                <span class="hero-badge">Supervised ML</span>
                <span class="hero-badge">.pkl Model</span>
                <span class="hero-badge">API + Grasshopper Prediction</span>
            </div>
            <div class="hero-meta">
                <span><i class="live-dot"></i>Model online</span>
                <span>Validated: {selected_model_name}</span>
                <span>4 facade states</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Project concept and jury workflow
# -----------------------------------------------------------------------------
section_header(
    "01 / Architectural problem",
    "Why a fixed facade is not enough",
    "Sun, radiation, daylight, and heat change continuously. A fixed facade can only offer one response to many different environmental conditions.",
)
st.markdown(
    """
    <div class="story-grid three">
        <div class="story-card problem">
            <div class="card-number">Challenge 01</div>
            <h3>Solar Gain</h3>
            <p>Fixed facades cannot respond to high radiation and overheating as solar exposure changes across the day.</p>
        </div>
        <div class="story-card problem">
            <div class="card-number">Challenge 02</div>
            <h3>Daylight Balance</h3>
            <p>Too much shading reduces useful daylight, while too much openness increases glare and visual discomfort.</p>
        </div>
        <div class="story-card problem">
            <div class="card-number">Challenge 03</div>
            <h3>Hot Climate Response</h3>
            <p>The envelope needs a smart response that changes with time, orientation, sun position, and weather.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

section_header(
    "02 / Smart facade idea",
    "Environmental data becomes facade movement",
    "The facade is treated as an adaptive environmental system rather than a fixed visual layer.",
)
st.markdown(
    """
    <div class="idea-panel">
        <div class="idea-copy">
            <h3>Environmental input to architectural output</h3>
            <p>The system reads radiation, daylight, orientation, sun position, and temperature. A supervised ML model predicts the best louvre state: Open, Balanced, Shaded, or Closed.</p>
        </div>
        <div class="model-note">
            <h3>Model-led visualization</h3>
            <p>The dashboard does not manually choose the image. The ML model predicts the angle first, then the dashboard displays the matching exported Grasshopper louvre state.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

section_header(
    "03 / Full ML workflow",
    "From Grasshopper geometry to live facade prediction",
    "The complete pipeline keeps geometry, environmental data, model training, API delivery, and architectural output connected.",
)
workflow_steps = [
    ("01", "Grasshopper Louvre Geometry", "Parametric louvre facade"),
    ("02", "Environmental Input Simulation", "Radiation, daylight, sun angles, orientation, time, temperature"),
    ("03", "CSV Dataset Export", "data/louvre_dataset.csv"),
    ("04", "Data Cleaning + Feature Engineering", "solar_score, heat_risk, glare_risk, west_afternoon_risk, summer_risk"),
    ("05", f"Selected {selected_model_name} Model", "Compared against six supervised classifiers"),
    ("06", "Saved .pkl Model", "models/louvre_model_bundle.pkl"),
    ("07", "Flask API Prediction Layer", "api/louvre_api.py exposes /predict_louvre"),
    ("08", "Grasshopper + Streamlit Output", "Returns mode, angle, and openness"),
]
workflow_html = ""
for index, (number, text, detail) in enumerate(workflow_steps):
    workflow_html += (
        f'<div class="workflow-step"><span class="number">STEP {number}</span><strong>{text}</strong><small>{detail}</small></div>'
    )
    if index < len(workflow_steps) - 1:
        workflow_html += '<div class="workflow-arrow">&#8594;</div>'

st.markdown(
    f"""
    <style>
        .workflow {{ grid-template-columns: 1fr .2fr 1fr .2fr 1fr .2fr 1fr .2fr 1fr .2fr 1fr .2fr 1fr .2fr 1fr; }}
        @media (max-width: 900px) {{
            .workflow {{ grid-template-columns: 1fr; }}
            .workflow-arrow {{ transform: rotate(90deg); }}
        }}
    </style>
    <div class="workflow">{workflow_html}</div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="note-card">
        <strong>How the saved model connects to the interface.</strong><br>
        The .pkl file stores the trained model. The API loads this .pkl file, receives environmental inputs from Grasshopper or Streamlit, passes them to the trained model, and returns the predicted louvre response.
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Architectural application
# -----------------------------------------------------------------------------
section_header(
    "04 / Architectural application",
    "Architectural application on the research center",
    "The adaptive louvre system is applied to the main research facade as an environmental skin, connecting the machine learning prediction to the real building design.",
)

available_application_images = [
    image_details
    for image_details in BUILDING_APPLICATION_IMAGES
    if image_details[0].exists()
]

if available_application_images:
    application_columns = st.columns(len(available_application_images), gap="large")
    for application_column, (image_path, caption_title, caption_text) in zip(
        application_columns, available_application_images
    ):
        with application_column:
            with st.container(border=True):
                st.image(str(image_path), width="stretch")
                st.markdown(
                    f"""
                    <div class="application-caption">
                        <strong>{caption_title}</strong>
                        <span>{caption_text}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
else:
    st.info("Architectural application renders are not currently available.")

st.markdown(
    """
    <div class="application-note">
        <strong>From building design to live prediction.</strong><br>
        These renders show the architectural application. The live demo below shows the ML prediction that selects the louvre state.
    </div>
    """,
    unsafe_allow_html=True,
)


tab_live, tab_states, tab_model, tab_data, tab_charts = st.tabs(
    ["05 Live Demo", "06 Facade Responses", "07 How It Learns", "08 Data Evidence", "09 Analytics"]
)


# -----------------------------------------------------------------------------
# Live prediction
# -----------------------------------------------------------------------------
with tab_live:
    section_header(
        "05 / Live scenario demo",
        "Test the trained facade response",
        "Adjust the environmental conditions. The trained model updates the operating mode and displays the matching state exported from the actual Grasshopper louvre system.",
    )

    st.markdown(
        """
        <div class="scenario-intro">
            <div><h3>Start with a design scenario</h3><span>Each preset loads a complete environmental condition into the live model.</span></div>
        </div>
        <div class="status-strip">
            <span class="status-badge">Dataset loaded</span>
            <span class="status-badge">Model loaded</span>
            <span class="status-badge">API-ready workflow</span>
            <span class="status-badge">Live prediction active</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    preset_columns = st.columns(4, gap="small")
    for preset_column, preset_name in zip(preset_columns, SCENARIO_PRESETS):
        with preset_column:
            st.button(
                preset_name,
                key=f"preset_{preset_name}",
                on_click=apply_preset,
                args=(preset_name,),
            )

    active_preset = st.session_state.get("active_preset", "Custom slider condition")
    st.markdown(
        f'<div class="active-scenario"><b>Active scenario:</b> {active_preset}</div>',
        unsafe_allow_html=True,
    )

    controls_col, image_col, results_col = st.columns([1.0, 1.7, 0.92], gap="large")

    with controls_col:
        with st.container(border=True):
            st.markdown("### Environmental inputs")
            month = st.slider("Month", 1, 12, key="month")
            valid_day_max = monthrange(2025, month)[1]
            if st.session_state.day > valid_day_max:
                st.session_state.day = valid_day_max
            day = st.slider("Day of month", 1, valid_day_max, key="day")
            hour = st.slider("Hour", 6, 18, key="hour")
            orientation_code = st.slider(
                "Orientation", 0, 3, key="orientation_code",
                help="0 = North, 1 = East, 2 = South, 3 = West",
            )
            st.caption("0 North | 1 East | 2 South | 3 West")
            radiation = st.slider(
                "Radiation (W/m2)", 0.0, 1000.0, step=5.0, key="radiation"
            )
            daylight = st.slider(
                "Daylight (lux)", 0.0, 1200.0, step=5.0, key="daylight"
            )
            outdoor_temperature = st.slider(
                "Outdoor Temperature (C)",
                0.0,
                60.0,
                step=0.5,
                key="outdoor_temperature",
            )

            with st.expander("Advanced geometry + sun position"):
                sun_altitude = st.slider(
                    "SunAltitude", 0.0, 90.0, step=0.5, key="sun_altitude"
                )
                sun_azimuth = st.slider(
                    "SunAzimuth", 0.0, 360.0, step=1.0, key="sun_azimuth"
                )
                panel_row = st.slider(
                    "PanelRow", 1, 10, key="panel_row"
                )
                panel_column = st.slider(
                    "PanelColumn", 1, 30, key="panel_column"
                )

    input_values = {
        "month": month,
        "day": day,
        "hour": hour,
        "orientation_code": orientation_code,
        "sun_altitude": sun_altitude,
        "sun_azimuth": sun_azimuth,
        "radiation": radiation,
        "daylight": daylight,
        "outdoor_temperature": outdoor_temperature,
        "panel_row": panel_row,
        "panel_column": panel_column,
    }

    prediction_row = prepare_input_row(input_values, features)
    predicted_mode = str(model.predict(prediction_row)[0])
    predicted_angle = int(angle_map.get(predicted_mode, 35))
    predicted_openness = int(openness_map.get(predicted_mode, 65))
    solar_score = float(prediction_row.iloc[0]["solar_score"])
    predicted_image = ANGLE_IMAGES[predicted_angle]

    with image_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="image-label">
                    <strong>Grasshopper facade state</strong>
                    <span class="angle-chip">{predicted_angle}&deg;</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.image(
                str(predicted_image),
                caption=f"Actual exported louvre geometry | {predicted_mode.title()} mode",
                width="stretch",
            )

    with results_col:
        metric_card("Predicted mode", predicted_mode.title(), "Saved live-bundle class", "terra")
        metric_card("Predicted angle", f"{predicted_angle}&deg;", "Grasshopper rotation state")
        metric_card("Openness", f"{predicted_openness}%", "Estimated facade porosity", "gold")
        metric_card("Solar score", f"{solar_score:,.0f}", "Radiation + temperature index")
        st.markdown(
            """
            <div class="system-card"><span>API status</span><strong class="status-active">Active</strong></div>
            <div class="system-card"><span>Model file</span><strong>louvre_model_bundle.pkl</strong></div>
            <div class="system-card"><span>API file</span><strong>louvre_api.py</strong></div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="explanation"><b>Facade response.</b> {explain_prediction(input_values, predicted_mode)}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Inspect the complete model input row"):
        st.dataframe(prediction_row.round(2), width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# Four architectural states
# -----------------------------------------------------------------------------
with tab_states:
    section_header(
        "06 / Architectural response library",
        "A facade calibrated to orientation and exposure",
        "Four exported Grasshopper states form a readable response range, from maximum daylight access to the deepest solar protection.",
    )

    state_details = [
        (15, "Open", "85% openness", "Maximum daylight and visual permeability"),
        (35, "Balanced", "65% openness", "Daylight access with moderate solar control"),
        (60, "Shaded", "40% openness", "Increased protection from radiation and glare"),
        (80, "Closed", "20% openness", "Strongest response to heat and solar exposure"),
    ]
    state_columns = st.columns(4, gap="medium")
    for state_column, (angle, name, openness_text, description) in zip(state_columns, state_details):
        with state_column:
            with st.container(border=True):
                st.image(str(ANGLE_IMAGES[angle]), width="stretch")
                st.markdown(
                    f'<div class="state-caption"><strong>{angle}&deg; / {name}</strong><span>{openness_text}<br>{description}</span></div>',
                    unsafe_allow_html=True,
                )

    st.markdown(
        """
        <div class="note-card">
            <strong>A discrete control strategy.</strong><br>
            The classifier selects one of four tested facade states. This keeps the prediction legible, links every output to a defined Grasshopper geometry, and makes the architectural response easy to evaluate.
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header(
        "El Minya orientation logic",
        "Facade response by orientation and climate pressure",
        "Orientation to climate pressure to predicted louvre state. These tendencies reflect the hot-dry solar context of El Minya, Upper Egypt.",
    )
    st.markdown(
        """
        <div class="orientation-strip">
            <div class="orientation-card">
                <div class="orientation-name">0 / North</div>
                <div class="orientation-arrow">&#8594;</div>
                <div class="orientation-state">15&deg; Open</div>
                <p>In El Minya, lower solar pressure usually allows a more open facade and better daylight access.</p>
                <div class="logic-line"><b>Climate pressure</b> lower &#8594; 85% openness</div>
            </div>
            <div class="orientation-card">
                <div class="orientation-name">1 / East</div>
                <div class="orientation-arrow">&#8594;</div>
                <div class="orientation-state">35&deg; Balanced</div>
                <p>Morning sun usually needs moderate shading that balances daylight and solar control.</p>
                <div class="logic-line"><b>Climate pressure</b> morning sun &#8594; 65% openness</div>
            </div>
            <div class="orientation-card">
                <div class="orientation-name">2 / South</div>
                <div class="orientation-arrow">&#8594;</div>
                <div class="orientation-state">60&deg; Shaded</div>
                <p>Strong midday exposure usually needs a denser response to reduce solar gain and overheating.</p>
                <div class="logic-line"><b>Climate pressure</b> strong midday &#8594; 40% openness</div>
            </div>
            <div class="orientation-card">
                <div class="orientation-name">3 / West</div>
                <div class="orientation-arrow">&#8594;</div>
                <div class="orientation-state">80&deg; Closed</div>
                <p>Harsh afternoon heat usually requires the deepest shade against heat gain and low-angle glare.</p>
                <div class="logic-line"><b>Climate pressure</b> harsh afternoon &#8594; 20% openness</div>
            </div>
        </div>
        <div class="application-note">
            <strong>Orientation is one input, not the only control.</strong><br>
            The final predicted state is not controlled by orientation alone. It also depends on radiation, daylight, temperature, hour, sun altitude, and sun azimuth.
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Interactive charts
# -----------------------------------------------------------------------------
with tab_charts:
    section_header(
        "09 / Environmental analytics",
        "Environmental patterns behind the facade response",
        "Interactive views show how generated climate scenarios relate to the labelled angles and modes used for supervised training.",
    )

    chart_left, chart_right = st.columns(2, gap="large")

    radiation_fig = px.scatter(
        df,
        x="radiation",
        y="target_angle",
        color="target_mode",
        color_discrete_map={
            "open": COLORS["green"],
            "balanced": COLORS["gold"],
            "shaded": COLORS["terracotta"],
            "closed": "#8f4941",
        },
        title="Radiation vs Target Angle",
        labels={"radiation": "Radiation (W/m2)", "target_angle": "Target angle (deg)", "target_mode": "Mode"},
        hover_data=["month", "hour", "orientation_code"],
        opacity=0.68,
    )
    apply_plotly_theme(radiation_fig)

    daylight_fig = px.scatter(
        df,
        x="daylight",
        y="target_angle",
        color="target_mode",
        color_discrete_map={
            "open": COLORS["green"],
            "balanced": COLORS["gold"],
            "shaded": COLORS["terracotta"],
            "closed": "#8f4941",
        },
        title="Daylight vs Target Angle",
        labels={"daylight": "Daylight (lux)", "target_angle": "Target angle (deg)", "target_mode": "Mode"},
        hover_data=["month", "hour", "orientation_code"],
        opacity=0.68,
    )
    apply_plotly_theme(daylight_fig)

    with chart_left:
        st.plotly_chart(radiation_fig, width="stretch")
        st.markdown('<div class="chart-caption"><b>Radiation vs Target Angle:</b> higher radiation usually leads to stronger shading.</div>', unsafe_allow_html=True)
    with chart_right:
        st.plotly_chart(daylight_fig, width="stretch")
        st.markdown('<div class="chart-caption"><b>Daylight vs Target Angle:</b> the system balances daylight against glare and overheating.</div>', unsafe_allow_html=True)

    counts = (
        df["target_mode"]
        .value_counts()
        .reindex(["open", "balanced", "shaded", "closed"])
        .fillna(0)
        .reset_index()
    )
    counts.columns = ["target_mode", "count"]
    mode_fig = px.bar(
        counts,
        x="target_mode",
        y="count",
        color="target_mode",
        color_discrete_map={
            "open": COLORS["green"],
            "balanced": COLORS["gold"],
            "shaded": COLORS["terracotta"],
            "closed": "#8f4941",
        },
        title="Target Mode Distribution",
        labels={"target_mode": "Target mode", "count": "Number of rows"},
        text_auto=True,
    )
    mode_fig.update_layout(showlegend=False)
    apply_plotly_theme(mode_fig)

    solar_fig = px.scatter(
        df,
        x="solar_score",
        y="target_angle",
        color="target_mode",
        color_discrete_map={
            "open": COLORS["green"],
            "balanced": COLORS["gold"],
            "shaded": COLORS["terracotta"],
            "closed": "#8f4941",
        },
        title="Solar Score vs Target Angle",
        labels={"solar_score": "Solar score", "target_angle": "Target angle (deg)", "target_mode": "Mode"},
        hover_data=["radiation", "outdoor_temperature"],
        opacity=0.68,
    )
    apply_plotly_theme(solar_fig)

    with chart_left:
        st.plotly_chart(mode_fig, width="stretch")
        st.markdown('<div class="chart-caption"><b>Target Mode Distribution:</b> the dataset includes multiple facade responses.</div>', unsafe_allow_html=True)
    with chart_right:
        st.plotly_chart(solar_fig, width="stretch")
        st.markdown('<div class="chart-caption"><b>Solar Score vs Target Angle:</b> higher solar pressure usually leads to a more closed state.</div>', unsafe_allow_html=True)

    st.markdown("### Correlation matrix")
    numeric_df = df.select_dtypes(include="number")
    correlation = numeric_df.corr().round(2)
    correlation_fig = go.Figure(
        data=go.Heatmap(
            z=correlation.values,
            x=correlation.columns,
            y=correlation.columns,
            colorscale=[
                [0.0, "#8f4941"],
                [0.5, COLORS["panel_light"]],
                [1.0, COLORS["green"]],
            ],
            zmin=-1,
            zmax=1,
            colorbar=dict(title="r"),
            hovertemplate="%{y} / %{x}<br>Correlation: %{z:.2f}<extra></extra>",
        )
    )
    correlation_fig.update_layout(title="Correlation Between Numeric CSV Columns")
    apply_plotly_theme(correlation_fig, height=680)
    st.plotly_chart(correlation_fig, width="stretch")
    st.markdown('<div class="chart-caption"><b>Correlation Matrix:</b> shows which features relate most to louvre response.</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
with tab_data:
    section_header(
        "08 / Data + model evidence",
        "Evidence behind the trained response",
        "The original column names are preserved from export through training, API inference, and this dashboard.",
    )

    st.markdown(
        f"""
        <div class="stat-strip">
            <div class="stat-box"><span>Dataset rows</span><strong>{len(df):,}</strong></div>
            <div class="stat-box"><span>CSV columns</span><strong>{len(df.columns)}</strong></div>
            <div class="stat-box"><span>Strict holdout accuracy</span><strong>{FINAL_ACCURACY:.1%}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    base_input_columns = FINAL_MODEL_INPUTS
    target_columns = ["target_angle", "target_mode", "openness"]
    feature_pills = "".join(f'<span class="pill">{column}</span>' for column in base_input_columns)
    target_pills = "".join(f'<span class="pill target">{column}</span>' for column in target_columns)

    features_col, targets_col = st.columns([2, 1], gap="large")
    with features_col:
        st.markdown(
            f'<div class="column-list"><h4>Final model inputs</h4>{feature_pills}</div>',
            unsafe_allow_html=True,
        )
        eda_pills = "".join(f'<span class="pill">{column}</span>' for column in DERIVED_EDA_INDICATORS)
        st.markdown(
            f'<div class="column-list"><h4>Derived EDA / explanation indicators</h4>{eda_pills}<p>Useful for analysis and explanation; not part of the strict final model feature set.</p></div>',
            unsafe_allow_html=True,
        )
    with targets_col:
        st.markdown(
            f'<div class="column-list"><h4>Supervised targets</h4>{target_pills}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="system-card"><span>Dataset file</span><strong>data/louvre_dataset.csv</strong></div>
        <div class="system-card"><span>Model file</span><strong>models/louvre_model_bundle.pkl</strong></div>
        <div class="system-card"><span>Bundle contents</span><strong>model, features, angle_map, openness_map, metrics</strong></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Dataset preview")
    rows_to_show = st.slider("Rows to display", 5, min(100, len(df)), 20)
    st.dataframe(df.head(rows_to_show), width="stretch", hide_index=True)

    with st.expander("Open numeric summary"):
        st.dataframe(df.describe().round(2), width="stretch")


# -----------------------------------------------------------------------------
# Model explanation
# -----------------------------------------------------------------------------
with tab_model:
    section_header(
        "07 / How the facade learns",
        "How environmental data becomes a decision",
        "Follow the information from sensed conditions to a saved, reusable model and finally to a readable architectural response.",
    )

    section_header(
        "07A / Model evaluation",
        "Model Comparison + Final Selected Model",
        "Six classifiers were compared under stricter validation. The final evidence uses days excluded from training and removes the target-defining solar score.",
    )
    evaluation_columns = st.columns(4, gap="small")
    evaluation_values = [
        ("Selected model", selected_model_name),
        ("Validation", "Unseen days"),
        ("Accuracy", f"{FINAL_ACCURACY:.1%}"),
        ("Weighted F1", f"{FINAL_WEIGHTED_F1:.1%}"),
    ]
    for column, (label, value) in zip(evaluation_columns, evaluation_values):
        with column:
            st.markdown(
                f'<div class="stat-box"><span>{label}</span><strong>{value}</strong></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="selected-model-card"><span>Selected Final Model</span><strong>Random Forest</strong>Strict unseen-days holdout | 98.0% accuracy | 98.0% weighted F1 | 198 / 202 correct</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="note-card"><strong>Selection rationale</strong><br>Random Forest was selected because it performed best under strict unseen-days validation. Decision Tree is still useful as an explainability reference because it is easier to explain as rule-based architectural logic. The stricter validation avoids relying on overly direct target-related features such as <code>solar_score</code>.</div>',
        unsafe_allow_html=True,
    )

    comparison_df = load_strict_comparison()
    st.markdown("### Classifier comparison")
    if not comparison_df.empty:
            comparison_display = comparison_df.rename(
                columns={
                    "model": "Model",
                    "accuracy": "Accuracy",
                    "weighted_f1": "Weighted F1",
                    "weighted_precision": "Precision",
                    "weighted_recall": "Recall",
                    "evaluation": "Validation",
                }
            )
            comparison_display = comparison_display[["Model", "Accuracy", "Weighted F1", "Precision", "Recall"]]
            comparison_display.insert(
                1,
                "Status",
                comparison_display["Model"].map(lambda name: "Selected Final Model" if name == FINAL_MODEL_NAME else "Compared"),
            )
            metric_columns = ["Accuracy", "Weighted F1", "Precision", "Recall"]
            comparison_display[metric_columns] = comparison_display[metric_columns].map(lambda value: f"{value:.1%}")
            st.dataframe(comparison_display, width="stretch", hide_index=True)

            comparison_chart_data = comparison_df[["model", "accuracy", "weighted_f1"]].melt(
                id_vars="model",
                var_name="metric",
                value_name="score",
            )
            comparison_chart_data["metric"] = comparison_chart_data["metric"].map(
                {"accuracy": "Accuracy", "weighted_f1": "Weighted F1"}
            )
            comparison_fig = px.bar(
                comparison_chart_data,
                x="model",
                y="score",
                color="metric",
                barmode="group",
                labels={"model": "Model", "score": "Score", "metric": "Metric"},
                title="Strict Unseen-Days Classifier Performance",
                color_discrete_map={"Accuracy": COLORS["terracotta"], "Weighted F1": COLORS["gold"]},
            )
            comparison_fig.update_yaxes(tickformat=".0%", range=[0.7, 1.0])
            apply_plotly_theme(comparison_fig, height=430)
            st.plotly_chart(comparison_fig, width="stretch")
    else:
        st.info("Run Codes/strict_ml_validation.py to generate the strict classifier comparison.")

    st.markdown("### Random Forest confusion matrix")
    if STRICT_CONFUSION_MATRIX_PATH.exists():
        st.image(str(STRICT_CONFUSION_MATRIX_PATH), width="stretch")
    else:
        st.warning("The strict confusion matrix image is not available. Run Codes/strict_ml_validation.py.")
    st.caption(
        "Random Forest predicted 198 out of 202 unseen-day test cases correctly. Only 4 cases were misclassified: 2 open as balanced and 2 closed as shaded."
    )
    if STRICT_SUMMARY_PATH.exists():
        st.caption("Evidence source: reports/louvre_strict_validation_summary.md")

    input_tags = "".join(
        f'<span class="learning-tag">{feature}</span>' for feature in FINAL_MODEL_INPUTS
    )
    eda_tags = "".join(
        f'<span class="learning-tag">{feature}</span>' for feature in DERIVED_EDA_INDICATORS
    )
    target_tags = "".join(
        f'<span class="learning-tag target">{target}</span>'
        for target in ["target_mode", "target_angle", "openness"]
    )
    st.markdown(
        f"""
        <div class="learning-path">
            <div class="learning-block">
                <div class="learning-index">01</div>
                <div class="learning-content">
                    <h3>Final model inputs</h3>
                    <p>Environmental, temporal, solar-position, and panel-location values used by the strict final model.</p>
                    <div class="learning-tags">{input_tags}</div>
                    <h3>Derived EDA / explanation indicators</h3>
                    <p>Useful for analysis and explanation, but separate from the strict final feature set.</p>
                    <div class="learning-tags">{eda_tags}</div>
                </div>
            </div>
            <div class="learning-connector"></div>
            <div class="learning-block">
                <div class="learning-index">02</div>
                <div class="learning-content">
                    <h3>Labelled facade response</h3>
                    <p>Every training row already includes the correct labelled facade response: its mode, angle, and openness.</p>
                    <div class="learning-tags">{target_tags}</div>
                </div>
            </div>
            <div class="learning-connector"></div>
            <div class="learning-block">
                <div class="learning-index">03</div>
                <div class="learning-content">
                    <h3>Selected supervised classifier</h3>
                    <p>Six classifiers were compared. Random Forest was selected from strict unseen-days validation, while the Decision Tree remains a separate explainability reference.</p>
                </div>
            </div>
            <div class="learning-connector"></div>
            <div class="learning-block">
                <div class="learning-index">04</div>
                <div class="learning-content">
                    <h3>Saved .pkl model</h3>
                    <p><b>models/louvre_model_bundle.pkl</b> stores the trained model, feature names, angle and openness mappings, and metrics. The saved bundle avoids retraining every time the dashboard or API starts.</p>
                </div>
            </div>
            <div class="learning-connector"></div>
            <div class="learning-block">
                <div class="learning-index">05</div>
                <div class="learning-content">
                    <h3>Flask API connection</h3>
                    <p><b>api/louvre_api.py</b> loads the .pkl file, receives values from Grasshopper or Streamlit, formats the same model features, and returns mode, angle, and openness.</p>
                </div>
            </div>
            <div class="learning-connector"></div>
            <div class="learning-result">
                <strong>06 / Grasshopper + Streamlit live prediction</strong>
                <span>Environmental input becomes a readable architectural response: Open 15&deg;, Balanced 35&deg;, Shaded 60&deg;, or Closed 80&deg;.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    explanation_left, explanation_right = st.columns([0.8, 1.2], gap="large")
    with explanation_left:
        st.markdown("### Learned output package")

        mapping_df = pd.DataFrame(
            {
                "target_mode": list(angle_map.keys()),
                "target_angle": list(angle_map.values()),
                "openness": [openness_map[mode] for mode in angle_map],
            }
        )
        st.dataframe(mapping_df, width="stretch", hide_index=True)

        st.markdown(
            f'<div class="stat-box"><span>Strict unseen-days accuracy</span><strong>{FINAL_ACCURACY:.1%}</strong></div>',
            unsafe_allow_html=True,
        )

    with explanation_right:
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        if hasattr(estimator, "feature_importances_"):
            importance_values = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            importance_values = abs(estimator.coef_).mean(axis=0)
        else:
            importance_values = [0] * len(features)
        importance_df = pd.DataFrame(
            {"Feature": features, "Importance": importance_values}
        ).sort_values("Importance", ascending=True)
        importance_fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Decision Tree Explainability Reference Only — Not Final Model",
            color="Importance",
            color_continuous_scale=[COLORS["green_dark"], COLORS["terracotta"]],
        )
        importance_fig.update_layout(coloraxis_showscale=False)
        apply_plotly_theme(importance_fig, height=560)
        st.plotly_chart(importance_fig, width="stretch")
        st.caption(
            "solar_score was checked because it is strongly connected to the target-rule logic. The final reported 98.0% result comes from stricter validation that avoids relying on an overly direct shortcut."
        )

    st.markdown(
        """
        <div class="note-card">
            <strong>Geometry stays connected to the architecture.</strong><br>
            The dashboard does not approximate the louvres with a generic graphic. Each prediction selects an exported state from the actual Grasshopper facade model: 15, 35, 60, or 80 degrees. The interface therefore connects the model output directly to the project's designed geometry.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Features stored in the model bundle"):
        st.code("\n".join(features))

    st.caption(
        "Research prototype: predictions reflect patterns in louvre_dataset.csv and should be validated before connection to physical facade controls."
    )


# -----------------------------------------------------------------------------
# Closing statement
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="final-summary">
        <div class="section-kicker">10 / Final summary</div>
        <h2>Environmental input becomes architectural response.</h2>
        <p>This system converts environmental inputs into an architectural response. The trained supervised model predicts the appropriate louvre angle and openness, helping balance solar control, daylight access, and thermal comfort.</p>
        <div class="impact-grid">
            <div class="impact-card"><strong>Solar Control</strong><span>Reduces direct radiation and overheating.</span></div>
            <div class="impact-card"><strong>Daylight Balance</strong><span>Maintains useful daylight while limiting glare.</span></div>
            <div class="impact-card"><strong>Adaptive Research Environment</strong><span>Supports comfort and performance in a hot climate.</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
