r"""Presentation dashboard for the Smart Vertical Farming ML system.

Run:
    venv\Scripts\python.exe -m streamlit run dashboard\vertical_farming_dashboard.py
"""

from pathlib import Path
import sys
from textwrap import dedent

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Project paths and shared predictor
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "api"))

from vertical_farming_predictor import load_bundle, predict_vertical_farming


MODEL_PATH = ROOT / "models" / "vertical_farming_model_bundle.pkl"
DATA_PATH = ROOT / "data" / "vertical_farming_dataset_enriched.csv"
RAW_DATA_PATH = ROOT / "data" / "vertical_farming_dataset.csv"
REPORTS = ROOT / "reports"
FARMING_COMPARISON_PATH = REPORTS / "farming_clustering_model_comparison.csv"
FARMING_CENTROIDS_PATH = REPORTS / "farming_cluster_centroids.csv"
FARMING_STRICT_SUMMARY_PATH = REPORTS / "farming_clustering_strict_summary.md"
ASSETS = ROOT / "assets"

MODE_IMAGES = {
    "normal_growth": ASSETS / "farming_normal.png",
    "heat_stress": ASSETS / "farming_heat.png",
    "dry_soil": ASSETS / "farming_dry.png",
    "low_light": ASSETS / "farming_low_light.png",
    "high_salinity": ASSETS / "farming_high_salinity.png",
    "high_humidity": ASSETS / "farming_high_humidity.png",
    "low_water": ASSETS / "farming_low_water.png",
}

COLORS = {
    "background": "#f4f8f3",
    "paper": "#fffdf8",
    "green": "#16845b",
    "deep": "#0b4935",
    "mint": "#dff3e7",
    "blue": "#2f80c9",
    "blue_soft": "#e5f3ff",
    "yellow": "#e9b949",
    "yellow_soft": "#fff5ce",
    "orange": "#df7845",
    "red": "#c84c43",
    "text": "#183a2f",
    "muted": "#60766d",
    "line": "rgba(11, 73, 53, 0.14)",
}

MODE_COLORS = {
    "normal_growth": "#16845b",
    "heat_stress": "#d85c3f",
    "dry_soil": "#cc7b36",
    "low_light": "#d9aa2b",
    "high_salinity": "#8b67b5",
    "high_humidity": "#318db4",
    "low_water": "#2f80c9",
}


st.set_page_config(
    page_title="Smart Vertical Farming Intelligence",
    page_icon="VF",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# -----------------------------------------------------------------------------
# Data and presentation helpers
# -----------------------------------------------------------------------------
@st.cache_resource
def get_bundle():
    return load_bundle(MODEL_PATH)


@st.cache_data
def get_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    return pd.DataFrame()


@st.cache_data
def get_report_table(path_string):
    path = Path(path_string)
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def mode_title(mode):
    return mode.replace("_", " ").title()


def section_header(number, title, text):
    st.markdown(
        f"""
        <div class="section-heading">
            <div class="section-number">{number}</div>
            <h2>{title}</h2>
            <p>{text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def output_card(label, value, detail, tone="green"):
    st.markdown(
        f"""
        <div class="output-card {tone}">
            <div class="output-label">{label}</div>
            <div class="output-value">{value}</div>
            <div class="output-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def action_value(value):
    if isinstance(value, bool):
        return "ON" if value else "OFF"
    return str(value)


def sensor_gauge(label, value, unit, minimum, maximum, accent):
    """Return a compact monitoring gauge for the live sensor console."""
    percentage = max(0, min(100, ((float(value) - minimum) / (maximum - minimum)) * 100))
    return (
        f'<div class="monitor-gauge" style="--gauge-value:{percentage:.1f}%;--gauge-accent:{accent};">'
        f'<div class="monitor-gauge-ring"><div class="monitor-gauge-core"><strong>{value}</strong><span>{unit}</span></div></div>'
        f'<div class="monitor-gauge-label">{label}</div></div>'
    )


def build_rack_diagram(inputs, actions, mode):
    """Create a responsive SVG rack whose visual state follows the prediction."""
    fan_on = bool(actions["fan"])
    misting_on = bool(actions["misting"])
    irrigation_level = str(actions["irrigation_level"]).upper()
    led_level = str(actions["led_level"]).upper()
    nutrient_on = bool(actions["nutrient_pump"])
    water_level = float(inputs["water_level"])
    low_water = water_level < 25 or mode == "low_water"
    warning_mode = mode in {"heat_stress", "dry_soil", "high_salinity", "low_water"}

    mode_accent = MODE_COLORS.get(mode, COLORS["green"])
    frame_stroke = "#ff725e" if mode == "heat_stress" else "#40e58c"
    irrigation_active = irrigation_level not in {"STOP", "OFF"}
    irrigation_width = {"LOW": 3, "NORMAL": 4, "HIGH": 6, "FLUSH": 8}.get(irrigation_level, 2)
    irrigation_color = "#23d7ff" if irrigation_active else "#42575d"
    led_color = {"HIGH": "#ffe568", "NORMAL": "#9d9855", "LOW": "#555b50"}.get(led_level, "#555b50")
    led_glow = "drop-shadow(0 0 8px rgba(243,201,79,.95))" if led_level == "HIGH" else "none"
    water_height = max(5, min(82, water_level * 0.82))
    water_y = 493 - water_height
    tank_stroke = "#ff625f" if low_water else "#23d7ff"
    tank_fill = "#3b2024" if low_water else "#142d35"

    tray_y_values = [145, 235, 325, 415]
    tray_groups = []
    led_groups = []
    mist_groups = []
    for tray_index, tray_y in enumerate(tray_y_values):
        plant_shapes = []
        for plant_index in range(7):
            x = 166 + plant_index * 54
            plant_shapes.append(
                f'<path d="M{x} {tray_y - 8} Q{x - 14} {tray_y - 31} {x - 28} {tray_y - 16} '
                f'Q{x - 15} {tray_y - 3} {x} {tray_y - 8} Q{x + 14} {tray_y - 31} {x + 28} {tray_y - 16} '
                f'Q{x + 15} {tray_y - 3} {x} {tray_y - 8}Z" fill="#65f58f" opacity="{0.88 + (plant_index % 2) * 0.08}"/>'
                f'<line x1="{x}" y1="{tray_y - 9}" x2="{x}" y2="{tray_y + 7}" stroke="#27b86a" stroke-width="3"/>'
            )
        tray_groups.append(
            f'<g class="tray-level"><rect x="125" y="{tray_y}" width="390" height="34" rx="10" fill="#142a25" stroke="#3ce68a" stroke-width="2"/>'
            f'<rect x="142" y="{tray_y + 10}" width="356" height="15" rx="7" fill="#1d4938"/>{"".join(plant_shapes)}</g>'
        )
        led_groups.append(
            f'<g class="led-system {"led-high" if led_level == "HIGH" else ""}"><rect x="142" y="{tray_y - 51}" width="356" height="9" rx="5" fill="{led_color}" style="filter:{led_glow};"/>'
            f'<line x1="155" y1="{tray_y - 37}" x2="485" y2="{tray_y - 37}" stroke="#e8c95e" stroke-width="1" opacity=".35"/></g>'
        )
        if misting_on:
            nozzle_x = 190 + tray_index * 70
            mist_groups.append(
                f'<g class="mist-active"><circle cx="{nozzle_x}" cy="{tray_y - 29}" r="4" fill="#23d7ff"/>'
                f'<circle cx="{nozzle_x - 8}" cy="{tray_y - 16}" r="3" fill="#73e8ff" opacity=".9"/>'
                f'<circle cx="{nozzle_x}" cy="{tray_y - 11}" r="2.5" fill="#73e8ff" opacity=".75"/>'
                f'<circle cx="{nozzle_x + 9}" cy="{tray_y - 17}" r="3" fill="#73e8ff" opacity=".9"/></g>'
            )

    fan_blades = "".join(
        f'<ellipse cx="625" cy="{195 + offset}" rx="13" ry="34" fill="#4bdcf2" transform="rotate({rotation} 625 225)"/>'
        for offset, rotation in [(0, 0), (30, 90), (0, 180), (30, 270)]
    )
    fan_class = "device-active" if fan_on else "device-idle"
    nutrient_class = "nutrient-active" if nutrient_on else "device-idle"
    warning_class = "system-warning" if warning_mode else "system-calm"

    sensor_points = [
        ("T", 105, 98, "Temperature"),
        ("RH", 224, 98, "Humidity"),
        ("LUX", 355, 98, "Light"),
        ("SM", 493, 98, "Soil"),
        ("EC", 105, 492, "EC"),
        ("pH", 224, 492, "pH"),
        ("CO2", 355, 492, "CO2"),
        ("H2O", 493, 492, "Water"),
    ]
    sensor_svg = "".join(
        f'<g class="sensor-node"><circle cx="{x}" cy="{y}" r="15" fill="#102329" stroke="#23d7ff" stroke-width="2"/>'
        f'<text x="{x}" y="{y + 4}" text-anchor="middle" font-size="8" font-weight="800" fill="#8bf5ff">{code}</text>'
        f'<text x="{x}" y="{y + 28}" text-anchor="middle" font-size="8" fill="#8fa9ad">{label}</text></g>'
        for code, x, y, label in sensor_points
    )

    status_chips = [
        ("Fan", fan_on, "air"),
        ("Misting", misting_on, "water"),
        (f"Irrigation {irrigation_level}", irrigation_active, "water"),
        (f"LED {led_level}", led_level == "HIGH", "light"),
        ("Nutrient pump", nutrient_on, "nutrient"),
        ("Water low", low_water, "warning"),
    ]
    chip_html = "".join(
        f'<span class="diagram-chip {kind} {"on" if active else "off"}"><i></i>{label}</span>'
        for label, active, kind in status_chips
    )

    return dedent(f"""
    <div class="rack-diagram-shell {warning_class}" data-mode="{mode}" data-fan="{str(fan_on).lower()}" data-misting="{str(misting_on).lower()}" data-irrigation="{irrigation_level}" data-led="{led_level}" data-nutrient="{str(nutrient_on).lower()}" data-low-water="{str(low_water).lower()}">
        <svg class="rack-svg" viewBox="0 0 760 560" role="img" aria-label="Live smart vertical farming system diagram">
            <defs>
                <filter id="softShadow" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#00dbb3" flood-opacity=".18"/></filter>
                <filter id="activeGlow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
                <linearGradient id="panelGradient" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#11191b"/><stop offset="1" stop-color="#17282b"/></linearGradient>
            </defs>
            <rect x="20" y="20" width="720" height="520" rx="30" fill="url(#panelGradient)" stroke="{mode_accent}" stroke-width="2" opacity=".98"/>
            <rect x="80" y="72" width="470" height="438" rx="18" fill="#0c1517" stroke="{frame_stroke}" stroke-width="7" filter="url(#softShadow)"/>
            <line class="irrigation-line {'irrigation-active' if irrigation_active else ''}" x1="102" y1="125" x2="102" y2="470" stroke="{irrigation_color}" stroke-width="{irrigation_width}" stroke-linecap="round" opacity="{1 if irrigation_active else .55}"/>
            {''.join(led_groups)}
            {''.join(tray_groups)}
            {''.join(mist_groups)}
            <g class="{fan_class}" style="filter:{'url(#activeGlow)' if fan_on else 'none'};">
                <circle cx="625" cy="225" r="61" fill="#102329" stroke="{'#23d7ff' if fan_on else '#4b6266'}" stroke-width="5"/>
                {fan_blades}
                <circle cx="625" cy="225" r="13" fill="{'#5df28c' if fan_on else '#617477'}"/>
            </g>
            <line x1="550" y1="225" x2="535" y2="225" stroke="{'#2f80c9' if fan_on else '#c3d2cd'}" stroke-width="5" stroke-linecap="round"/>
            <g class="water-tank {'tank-warning' if low_water else ''}">
                <rect x="575" y="345" width="105" height="158" rx="18" fill="{tank_fill}" stroke="{tank_stroke}" stroke-width="4"/>
                <rect x="587" y="{water_y}" width="81" height="{water_height}" rx="8" fill="{'#ff625f' if low_water else '#23bde8'}" opacity=".9"/>
                <path d="M575 372 H548 V455 H515" fill="none" stroke="{irrigation_color}" stroke-width="{irrigation_width}" stroke-linecap="round" stroke-linejoin="round"/>
            </g>
            <g class="{nutrient_class}" style="filter:{'url(#activeGlow)' if nutrient_on else 'none'};">
                <rect x="690" y="375" width="35" height="103" rx="12" fill="{'#173c2b' if nutrient_on else '#1d292b'}" stroke="{'#5df28c' if nutrient_on else '#53686b'}" stroke-width="3"/>
                <circle cx="707" cy="367" r="10" fill="{'#5df28c' if nutrient_on else '#53686b'}"/>
                <path d="M690 430 H680" stroke="{'#5df28c' if nutrient_on else '#53686b'}" stroke-width="4"/>
            </g>
            {sensor_svg}
        </svg>
        <div class="diagram-status">{chip_html}</div>
    </div>
    """).strip()


def chart_theme(fig, height=430):
    fig.update_layout(
        height=height,
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["paper"],
        font=dict(color=COLORS["text"], family="Arial"),
        title_font=dict(color=COLORS["deep"], size=19),
        margin=dict(l=42, r=25, t=70, b=48),
        legend=dict(bgcolor="rgba(255,255,255,0)"),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor=COLORS["green"],
            font_color=COLORS["text"],
        ),
    )
    fig.update_xaxes(gridcolor="rgba(11,73,53,.08)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(11,73,53,.08)", zeroline=False)
    return fig


PAIRWISE_CHARTS = {
    "Temperature vs Humidity": ("temperature", "humidity", "Temperature (C)", "Humidity (%)"),
    "Temperature vs Soil Moisture": ("temperature", "soil_moisture", "Temperature (C)", "Soil moisture (%)"),
    "Light Level vs Radiation": ("light_lux", "radiation", "Light level (lux)", "Radiation (W/m2)"),
    "EC / Salinity vs pH": ("ec_salinity", "ph", "EC / salinity", "pH"),
    "Water Level vs Soil Moisture": ("water_level", "soil_moisture", "Water level (%)", "Soil moisture (%)"),
    "Temperature vs Heat Stress Score": ("temperature", "heat_stress_score", "Temperature (C)", "Heat stress score"),
    "Soil Moisture vs Dryness Score": ("soil_moisture", "dryness_score", "Soil moisture (%)", "Dryness score"),
    "Light Level vs Low Light Score": ("light_lux", "low_light_score", "Light level (lux)", "Low light score"),
}

CONDITION_SENSOR_CHARTS = {
    "Temperature by Condition Mode": ("temperature", "Temperature (C)"),
    "Humidity by Condition Mode": ("humidity", "Humidity (%)"),
    "Soil Moisture by Condition Mode": ("soil_moisture", "Soil moisture (%)"),
    "Light Level by Condition Mode": ("light_lux", "Light level (lux)"),
    "EC / Salinity by Condition Mode": ("ec_salinity", "EC / salinity"),
    "Water Level by Condition Mode": ("water_level", "Water level (%)"),
}


PRESETS = {
    "Normal Growth": {
        "temperature": 25, "humidity": 62, "light_lux": 10500, "radiation": 350,
        "soil_moisture": 58, "water_level": 75, "ec_salinity": 1.5, "ph": 6.2,
        "co2": 650, "rack_level": 2, "tray_position": 3, "plant_density": 0.70,
        "month": 5, "hour": 10,
    },
    "Heat Stress": {
        "temperature": 38, "humidity": 39, "light_lux": 13000, "radiation": 850,
        "soil_moisture": 30, "water_level": 70, "ec_salinity": 1.6, "ph": 6.2,
        "co2": 720, "rack_level": 3, "tray_position": 4, "plant_density": 0.78,
        "month": 7, "hour": 14,
    },
    "Dry Soil": {
        "temperature": 31, "humidity": 48, "light_lux": 10000, "radiation": 500,
        "soil_moisture": 18, "water_level": 55, "ec_salinity": 1.7, "ph": 6.1,
        "co2": 680, "rack_level": 2, "tray_position": 2, "plant_density": 0.72,
        "month": 6, "hour": 12,
    },
    "Low Light": {
        "temperature": 24, "humidity": 66, "light_lux": 2600, "radiation": 120,
        "soil_moisture": 58, "water_level": 78, "ec_salinity": 1.5, "ph": 6.3,
        "co2": 700, "rack_level": 1, "tray_position": 5, "plant_density": 0.68,
        "month": 1, "hour": 8,
    },
    "High Salinity": {
        "temperature": 27, "humidity": 58, "light_lux": 9000, "radiation": 360,
        "soil_moisture": 42, "water_level": 72, "ec_salinity": 4.1, "ph": 7.2,
        "co2": 650, "rack_level": 4, "tray_position": 3, "plant_density": 0.80,
        "month": 8, "hour": 11,
    },
    "High Humidity": {
        "temperature": 27, "humidity": 92, "light_lux": 7800, "radiation": 300,
        "soil_moisture": 65, "water_level": 78, "ec_salinity": 1.5, "ph": 6.3,
        "co2": 690, "rack_level": 2, "tray_position": 3, "plant_density": 0.78,
        "month": 9, "hour": 10,
    },
    "Low Water": {
        "temperature": 28, "humidity": 55, "light_lux": 8500, "radiation": 410,
        "soil_moisture": 34, "water_level": 12, "ec_salinity": 1.8, "ph": 6.4,
        "co2": 640, "rack_level": 2, "tray_position": 4, "plant_density": 0.74,
        "month": 6, "hour": 13,
    },
}


def init_state():
    if "vf_inputs" not in st.session_state:
        st.session_state.vf_inputs = PRESETS["Normal Growth"].copy()
    if "vf_preset" not in st.session_state:
        st.session_state.vf_preset = "Normal Growth"


def set_preset(name):
    st.session_state.vf_inputs = PRESETS[name].copy()
    st.session_state.vf_preset = name
    for key, value in PRESETS[name].items():
        st.session_state[f"vf_{key}"] = value


def sensor_slider(label, key, min_value, max_value, step=1, fmt=None):
    widget_key = f"vf_{key}"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.vf_inputs[key]
    new_value = st.slider(
        label,
        min_value,
        max_value,
        step=step,
        format=fmt,
        key=widget_key,
    )
    st.session_state.vf_inputs[key] = new_value
    return new_value


# -----------------------------------------------------------------------------
# Bright farming visual system
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        :root {{
            --bg: {COLORS['background']};
            --paper: {COLORS['paper']};
            --green: {COLORS['green']};
            --deep: {COLORS['deep']};
            --mint: {COLORS['mint']};
            --blue: {COLORS['blue']};
            --blue-soft: {COLORS['blue_soft']};
            --yellow: {COLORS['yellow']};
            --yellow-soft: {COLORS['yellow_soft']};
            --orange: {COLORS['orange']};
            --red: {COLORS['red']};
            --text: {COLORS['text']};
            --muted: {COLORS['muted']};
        }}
        .stApp {{
            background:
                radial-gradient(circle at 92% 2%, rgba(47,128,201,.10), transparent 30rem),
                radial-gradient(circle at 5% 25%, rgba(22,132,91,.08), transparent 28rem),
                linear-gradient(180deg, #fbfdf9 0%, #f1f8f3 55%, #eef7fb 100%);
            color: var(--text);
        }}
        [data-testid="stHeader"] {{ background: rgba(250,253,249,.90); }}
        [data-testid="stToolbar"] {{ visibility: hidden; }}
        .block-container {{ max-width: 1500px; padding: 2rem 3rem 5rem; }}
        h1, h2, h3, h4, p, label, .stMarkdown {{ color: var(--text); }}

        .hero {{
            position: relative; overflow: hidden; padding: 3.5rem;
            border-radius: 30px; border: 1px solid rgba(11,73,53,.13);
            background: linear-gradient(125deg, rgba(255,253,248,.98), rgba(223,243,231,.96) 57%, rgba(229,243,255,.96));
            box-shadow: 0 26px 70px rgba(11,73,53,.11); margin-bottom: 2.4rem;
        }}
        .hero::after {{ content: ''; position: absolute; width: 340px; height: 340px; border-radius: 50%; right: -80px; top: -120px; background: rgba(233,185,73,.17); }}
        .hero-layout {{ display: grid; grid-template-columns: 1.55fr .45fr; gap: 2rem; align-items: center; position: relative; z-index: 1; }}
        .hero-preview {{ min-height: 230px; padding: 1.2rem; border-radius: 22px; background: rgba(255,255,255,.65); border: 1px solid rgba(11,73,53,.12); box-shadow: inset 0 0 0 1px rgba(255,255,255,.6), 0 15px 35px rgba(11,73,53,.08); }}
        .mini-rack {{ position: relative; width: 82%; height: 180px; margin: 12px auto; border: 5px solid var(--deep); border-radius: 14px; }}
        .mini-tray {{ position: absolute; left: 10%; right: 10%; height: 20px; border-radius: 7px; background: #e4f4e9; border: 1px solid #88cda5; }}
        .mini-tray::before {{ content: ''; position: absolute; left: 6%; right: 6%; top: -15px; height: 6px; border-radius: 4px; background: #f1d16f; }}
        .mini-tray::after {{ content: ''; position: absolute; left: 12%; right: 12%; top: -9px; height: 13px; background: radial-gradient(circle at 8px 8px, #4dae70 0 7px, transparent 8px) 0 0 / 34px 14px repeat-x; }}
        .mini-tray.one {{ top: 36px; }} .mini-tray.two {{ top: 76px; }} .mini-tray.three {{ top: 116px; }} .mini-tray.four {{ top: 156px; }}
        .preview-line {{ height: 4px; width: 58%; margin: 0 auto; border-radius: 3px; background: linear-gradient(90deg, var(--blue), var(--green), var(--yellow)); opacity: .75; }}
        .preview-water {{ position: absolute; left: 4%; top: 22px; bottom: 12px; width: 4px; border-radius: 4px; background: linear-gradient(180deg, #85caef, var(--blue)); animation: waterFlow 1.8s linear infinite; }}
        .preview-mist {{ position: absolute; right: 7%; top: 36px; width: 34px; height: 105px; background: radial-gradient(circle, rgba(84,174,228,.8) 0 2px, transparent 3px) 0 0 / 16px 18px; animation: mistMove 2.2s ease-in-out infinite alternate; }}
        .preview-air {{ position: absolute; right: -3px; top: 73px; width: 42px; height: 42px; border: 3px solid var(--blue); border-radius: 50%; animation: fanPulse 1.5s ease-in-out infinite; }}
        .preview-air::before, .preview-air::after {{ content: ''; position: absolute; left: 18px; top: 5px; width: 4px; height: 26px; border-radius: 4px; background: #86c9dc; }}
        .preview-air::after {{ transform: rotate(90deg); }}
        .preview-label {{ color: var(--muted); text-align: center; font-size: .68rem; font-weight: 800; letter-spacing: .11em; text-transform: uppercase; margin-top: .5rem; }}
        .motion-preview {{ margin: -1rem 0 2.2rem; padding: .8rem; border-radius: 22px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); box-shadow: 0 16px 38px rgba(11,73,53,.07); }}
        .motion-preview img {{ width: 100%; max-height: 390px; object-fit: cover; border-radius: 15px; display: block; }}
        .motion-caption {{ color: var(--muted); text-align: center; font-size: .78rem; padding: .75rem .4rem .15rem; }}
        @keyframes waterFlow {{ 0% {{ opacity:.45; transform:scaleY(.82); transform-origin:top; }} 50% {{ opacity:1; transform:scaleY(1); }} 100% {{ opacity:.45; transform:scaleY(.82); transform-origin:bottom; }} }}
        @keyframes mistMove {{ from {{ opacity:.35; transform:translateY(-3px); }} to {{ opacity:.9; transform:translateY(5px); }} }}
        @keyframes fanPulse {{ 0%,100% {{ box-shadow:0 0 0 0 rgba(47,128,201,.1); }} 50% {{ box-shadow:0 0 0 9px rgba(47,128,201,.1); }} }}
        .hero-kicker, .section-number {{ color: var(--green); font-size: .75rem; font-weight: 900; letter-spacing: .17em; text-transform: uppercase; }}
        .hero h1 {{ color: var(--deep); font-family: Georgia, serif; font-size: clamp(3.1rem, 5vw, 5.5rem); line-height: .98; letter-spacing: -.045em; font-weight: 500; max-width: 900px; margin: .7rem 0 1.1rem; }}
        .hero p {{ color: #426457; max-width: 850px; font-size: 1.06rem; line-height: 1.75; }}
        .badge-row {{ display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.5rem; position: relative; z-index: 1; }}
        .badge {{ padding: .48rem .75rem; border-radius: 999px; background: rgba(255,255,255,.75); border: 1px solid rgba(11,73,53,.15); color: var(--deep); font-size: .71rem; font-weight: 800; letter-spacing: .04em; }}

        .section-heading {{ margin: 2.8rem 0 1.15rem; max-width: 940px; }}
        .section-heading h2 {{ color: var(--deep); font-family: Georgia, serif; font-size: 2.35rem; line-height: 1.12; font-weight: 500; margin: .3rem 0 .45rem; }}
        .section-heading p {{ color: var(--muted); line-height: 1.7; margin: 0; }}

        .problem-grid, .sensor-grid, .mode-grid {{ display: grid; gap: .8rem; }}
        .problem-grid {{ grid-template-columns: repeat(3, 1fr); }}
        .sensor-grid {{ grid-template-columns: repeat(4, 1fr); }}
        .mode-grid {{ grid-template-columns: repeat(4, 1fr); }}
        .problem-card, .sensor-card, .mode-card {{ background: rgba(255,253,248,.94); border: 1px solid rgba(11,73,53,.12); border-radius: 18px; box-shadow: 0 12px 32px rgba(11,73,53,.06); }}
        .problem-card {{ min-height: 165px; padding: 1.45rem; border-top: 4px solid var(--orange); }}
        .problem-card h3, .sensor-card h3 {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.25rem; margin: .35rem 0 .55rem; }}
        .problem-card p, .sensor-card p {{ color: var(--muted); font-size: .84rem; line-height: 1.6; margin: 0; }}
        .card-kicker {{ color: var(--orange); font-size: .66rem; font-weight: 900; letter-spacing: .13em; text-transform: uppercase; }}
        .sensor-card {{ min-height: 145px; padding: 1.25rem; }}
        .sensor-icon {{ width: 38px; height: 38px; display: flex; align-items: center; justify-content: center; border-radius: 11px; background: var(--mint); color: var(--green); font-size: .72rem; font-weight: 900; }}
        .sensor-card:nth-child(4n+2) .sensor-icon, .sensor-card:nth-child(4n) .sensor-icon {{ background: var(--blue-soft); color: var(--blue); }}
        .sensor-card:nth-child(3) .sensor-icon {{ background: var(--yellow-soft); color: #a77700; }}
        .component-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .75rem; }}
        .component-card {{ min-height: 160px; padding: 1.25rem; border-radius: 17px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); box-shadow: 0 10px 28px rgba(11,73,53,.055); }}
        .component-code {{ display: inline-flex; align-items: center; justify-content: center; min-width: 40px; height: 34px; padding: 0 .45rem; border-radius: 9px; background: var(--mint); color: var(--green); font-size: .65rem; font-weight: 900; letter-spacing: .06em; }}
        .component-card.water .component-code {{ background: var(--blue-soft); color: var(--blue); }}
        .component-card.light .component-code {{ background: var(--yellow-soft); color: #9b7100; }}
        .component-card.control .component-code {{ background: #f0eafb; color: #7655a2; }}
        .component-card h3 {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.15rem; margin: .65rem 0 .4rem; }}
        .component-card p {{ color: var(--muted); font-size: .8rem; line-height: 1.55; margin: 0; }}

        .concept-flow {{ display: grid; grid-template-columns: 1fr .18fr 1fr .18fr 1fr; gap: .7rem; align-items: stretch; }}
        .concept-step {{ padding: 1.45rem; border-radius: 18px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); }}
        .concept-step span {{ color: var(--green); font-size: .68rem; font-weight: 900; letter-spacing: .13em; text-transform: uppercase; }}
        .concept-step strong {{ display: block; color: var(--deep); font-family: Georgia, serif; font-size: 1.3rem; margin: .45rem 0; }}
        .concept-step p {{ color: var(--muted); font-size: .83rem; line-height: 1.55; margin: 0; }}
        .flow-arrow {{ color: var(--green); font-size: 1.4rem; display: flex; align-items: center; justify-content: center; }}

        .workflow {{ display: grid; grid-template-columns: repeat(13, auto); gap: .45rem; margin: 1rem 0 1.2rem; align-items: stretch; }}
        .workflow-card {{ min-height: 168px; padding: 1.2rem; border-radius: 17px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); position: relative; }}
        .workflow-card .step {{ color: var(--green); font-size: .67rem; font-weight: 900; letter-spacing: .12em; }}
        .workflow-card strong {{ display: block; color: var(--deep); margin: .75rem 0 .45rem; line-height: 1.35; }}
        .workflow-card p {{ color: var(--muted); font-size: .76rem; line-height: 1.55; margin: 0; }}
        .workflow-card:nth-child(4), .workflow-card:nth-child(8) {{ border-color: rgba(47,128,201,.25); background: #f7fcff; }}
        .workflow-arrow {{ display: flex; align-items: center; justify-content: center; color: var(--blue); font-size: 1.15rem; font-weight: 900; }}
        .workflow-note {{ padding: 1.25rem 1.45rem; border-radius: 15px; background: var(--blue-soft); border: 1px solid rgba(47,128,201,.22); color: #245d84; line-height: 1.65; }}
        .selected-cluster-card {{ margin: 1rem 0 1.4rem; padding: 1.35rem 1.55rem; border-radius: 8px; border: 1px solid rgba(22,132,91,.38); border-left: 6px solid var(--green); background: var(--mint); color: var(--deep); line-height: 1.65; }}
        .selected-cluster-card span {{ display: block; color: var(--green); font-size: .76rem; font-weight: 900; letter-spacing: 0; text-transform: uppercase; }}
        .selected-cluster-card strong {{ display: block; margin: .2rem 0 .35rem; font-family: Georgia, serif; font-size: 1.75rem; font-weight: 500; }}

        .presentation-flow {{
            display: flex; align-items: stretch; gap: .45rem; overflow-x: auto;
            padding: .45rem .15rem 1rem; margin: .7rem 0 .35rem;
            scrollbar-color: rgba(22,132,91,.28) transparent;
        }}
        .flow-stage {{
            flex: 1 0 158px; min-height: 220px; padding: 1.05rem;
            border-radius: 17px; background: rgba(255,253,248,.97);
            border: 1px solid rgba(11,73,53,.13); border-top: 4px solid var(--green);
            box-shadow: 0 10px 28px rgba(11,73,53,.055);
            transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
        }}
        .flow-stage:hover {{ transform: translateY(-4px); box-shadow: 0 16px 34px rgba(11,73,53,.11); border-color: rgba(22,132,91,.38); }}
        .flow-stage.blue {{ border-top-color: var(--blue); background: #f8fcff; }}
        .flow-stage.yellow {{ border-top-color: var(--yellow); background: #fffdf5; }}
        .flow-stage.control {{ border-top-color: #8062a6; background: #fbf9ff; }}
        .flow-stage-icon {{
            display: inline-flex; align-items: center; justify-content: center;
            min-width: 42px; height: 34px; padding: 0 .5rem; border-radius: 9px;
            background: var(--mint); color: var(--green); font-size: .62rem;
            font-weight: 900; letter-spacing: .06em;
        }}
        .flow-stage.blue .flow-stage-icon {{ background: var(--blue-soft); color: var(--blue); }}
        .flow-stage.yellow .flow-stage-icon {{ background: var(--yellow-soft); color: #936c05; }}
        .flow-stage.control .flow-stage-icon {{ background: #eee8f7; color: #72549a; }}
        .flow-stage h3 {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.02rem; line-height: 1.25; margin: .72rem 0 .5rem; }}
        .flow-stage ul {{ padding: 0; margin: 0; list-style: none; }}
        .flow-stage li {{ color: var(--muted); font-size: .72rem; line-height: 1.45; margin: .25rem 0; padding-left: .72rem; position: relative; }}
        .flow-stage li::before {{ content: ''; position: absolute; left: 0; top: .48rem; width: 4px; height: 4px; border-radius: 50%; background: var(--green); }}
        .flow-stage.blue li::before {{ background: var(--blue); }}
        .flow-stage.yellow li::before {{ background: var(--yellow); }}
        .flow-stage.control li::before {{ background: #8062a6; }}
        .flow-connector-modern {{ flex: 0 0 25px; display: flex; align-items: center; justify-content: center; color: var(--blue); font-size: 1.15rem; font-weight: 900; }}
        .flow-caption {{ margin: .25rem 0 1.3rem; padding: .85rem 1.1rem; border-radius: 12px; background: linear-gradient(90deg, var(--mint), var(--blue-soft)); color: #285f4e; font-size: .82rem; line-height: 1.55; text-align: center; border: 1px solid rgba(22,132,91,.13); }}

        .ml-story-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; margin: .8rem 0 1.15rem; }}
        .ml-story-card {{ min-height: 205px; padding: 1.25rem; border-radius: 17px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); border-top: 4px solid var(--green); box-shadow: 0 10px 28px rgba(11,73,53,.055); }}
        .ml-story-card.blue {{ border-top-color: var(--blue); background: #f8fcff; }}
        .ml-story-card.yellow {{ border-top-color: var(--yellow); background: #fffdf5; }}
        .ml-story-card.control {{ border-top-color: #8062a6; background: #fbf9ff; }}
        .ml-story-card h3 {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.15rem; margin: .65rem 0 .45rem; }}
        .ml-story-card p {{ color: var(--muted); font-size: .78rem; line-height: 1.55; margin: 0; }}
        .ml-mini-tags {{ display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .75rem; }}
        .ml-mini-tags span {{ padding: .27rem .43rem; border-radius: 6px; background: var(--mint); color: var(--deep); font-size: .62rem; font-weight: 800; }}
        .ml-story-card.blue .ml-mini-tags span {{ background: var(--blue-soft); color: #245f89; }}
        .ml-story-card.yellow .ml-mini-tags span {{ background: var(--yellow-soft); color: #856207; }}
        .ml-story-card.control .ml-mini-tags span {{ background: #eee8f7; color: #72549a; }}
        .decision-flow {{ display: grid; grid-template-columns: repeat(11, auto); gap: .42rem; align-items: stretch; margin: .9rem 0 1.3rem; }}
        .decision-step {{ min-height: 120px; padding: .9rem; border-radius: 14px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); display: flex; flex-direction: column; justify-content: center; }}
        .decision-step span {{ color: var(--green); font-size: .6rem; font-weight: 900; letter-spacing: .1em; }}
        .decision-step strong {{ color: var(--deep); font-size: .84rem; line-height: 1.35; margin-top: .35rem; }}
        .live-motion-card {{ margin-top: 1rem; padding: .65rem; border-radius: 16px; background: linear-gradient(145deg, #f7fcf9, #eef8ff); border: 1px solid rgba(11,73,53,.12); }}
        .live-motion-label {{ color: var(--muted); text-align: center; font-size: .74rem; line-height: 1.5; padding: .55rem .3rem .1rem; }}
        .preset-guide {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: .45rem; margin: .75rem 0 1.1rem; }}
        .preset-guide-item {{ min-height: 92px; padding: .75rem; border-radius: 12px; background: #172124; border: 1px solid #314346; border-top: 3px solid var(--guide); box-shadow: 0 7px 18px rgba(5,17,18,.08); }}
        .preset-guide-item strong {{ display: block; color: #eef6f3; font-size: .72rem; margin-bottom: .28rem; }}
        .preset-guide-item span {{ color: #8fa4a4; font-size: .64rem; line-height: 1.4; }}
        .preset-guide-title {{ color: #67e894; font-size: .72rem; font-weight: 900; letter-spacing: .1em; text-transform: uppercase; margin-top: .3rem; }}
        .cluster-note {{ padding: .8rem .9rem; margin: -.1rem 0 .65rem; border-radius: 11px; background: var(--blue-soft); border: 1px solid rgba(47,128,201,.18); color: #315f7c; font-size: .7rem; line-height: 1.5; }}

        .live-control-intro {{ padding: 1rem 1.2rem; margin-bottom: .85rem; border-radius: 15px; background: linear-gradient(90deg, #182326, #122e2a); border: 1px solid rgba(74,235,171,.24); color: #b9cbc8; font-size: .82rem; line-height: 1.65; box-shadow: 0 14px 34px rgba(5,18,18,.13); }}
        .live-control-intro strong {{ color: #72f59c; }}
        .live-console-title {{ color: #78f49d; font-family: Arial, sans-serif; font-size: .72rem; font-weight: 900; letter-spacing: .14em; text-transform: uppercase; margin: .2rem 0 .8rem; }}
        .monitor-gauge-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: .65rem; margin: .4rem 0 1rem; }}
        .monitor-gauge {{ text-align: center; padding: .65rem .25rem; border-radius: 13px; background: #111c1e; border: 1px solid rgba(91,231,197,.13); }}
        .monitor-gauge-ring {{ width: 82px; height: 82px; margin: auto; padding: 6px; border-radius: 50%; background: conic-gradient(var(--gauge-accent) var(--gauge-value), #2c393b 0); filter: drop-shadow(0 0 7px color-mix(in srgb, var(--gauge-accent) 45%, transparent)); }}
        .monitor-gauge-core {{ width: 100%; height: 100%; border-radius: 50%; background: #121b1d; display: flex; flex-direction: column; align-items: center; justify-content: center; border: 1px solid #344548; }}
        .monitor-gauge-core strong {{ color: #f2f7f5; font-family: Arial, sans-serif; font-size: 1.08rem; line-height: 1; }}
        .monitor-gauge-core span {{ color: #7ee9e7; font-size: .55rem; margin-top: .25rem; }}
        .monitor-gauge-label {{ color: #9db0ad; font-size: .62rem; font-weight: 800; letter-spacing: .07em; text-transform: uppercase; margin-top: .5rem; }}
        .condition-monitor-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: .4rem; margin: .5rem 0 .9rem; }}
        .condition-monitor-chip {{ padding: .55rem .6rem; border-radius: 7px; border: 1px solid #3e5154; color: #819396; background: #131d1f; font-size: .63rem; font-weight: 800; line-height: 1.25; }}
        .condition-monitor-chip.active {{ color: #eaffef; border-color: var(--mode-color); background: color-mix(in srgb, var(--mode-color) 18%, #131d1f); box-shadow: 0 0 14px color-mix(in srgb, var(--mode-color) 30%, transparent); }}

        .st-key-live_sensor_zone, .st-key-live_rack_zone, .st-key-live_output_zone {{ background: linear-gradient(145deg, #192225, #111719) !important; border: 1px solid #304448 !important; border-radius: 20px !important; box-shadow: inset 0 0 0 1px rgba(255,255,255,.025), 0 20px 45px rgba(4,17,18,.16) !important; }}
        .st-key-live_sensor_zone h3, .st-key-live_sensor_zone h4, .st-key-live_rack_zone h3, .st-key-live_rack_zone h4, .st-key-live_output_zone h3, .st-key-live_output_zone h4 {{ color: #70ef98 !important; font-family: Arial, sans-serif !important; letter-spacing: .035em; }}
        .st-key-live_sensor_zone p, .st-key-live_sensor_zone label, .st-key-live_sensor_zone .stMarkdown, .st-key-live_rack_zone p, .st-key-live_rack_zone .stMarkdown, .st-key-live_output_zone p, .st-key-live_output_zone .stMarkdown {{ color: #c0cfcc !important; }}
        .st-key-live_sensor_zone [data-testid="stExpander"] {{ background: #111b1d; border-color: #33484b; }}
        .st-key-live_sensor_zone [data-testid="stExpander"] summary {{ color: #9de9d6; }}
        .st-key-live_sensor_zone hr {{ border-color: #314144; }}
        .st-key-live_sensor_zone div[data-testid="stButton"] > button {{ min-height: 45px; background: #131d1f; color: #a6b8b4; border-color: #3a4c4f; font-size: .72rem; }}
        .st-key-live_sensor_zone div[data-testid="stButton"] > button:hover {{ color: #72f59c; border-color: #52de91; box-shadow: 0 0 15px rgba(82,222,145,.18); }}
        .st-key-live_sensor_zone [data-testid="stSlider"] [data-baseweb="slider"] {{ color: #46df9a; }}
        .st-key-live_sensor_zone .status-badge {{ background: #163229; border-color: rgba(82,222,145,.3); color: #83efaa; }}
        .st-key-live_rack_zone .rack-header strong {{ color: #7cf5a2; font-family: Arial, sans-serif; letter-spacing: .08em; text-transform: uppercase; font-size: 1rem; }}
        .st-key-live_rack_zone .rack-diagram-shell {{ background: #0d1517; border-color: #2d5551; box-shadow: inset 0 0 30px rgba(35,215,255,.035), 0 0 22px rgba(0,219,179,.07); }}
        .st-key-live_rack_zone .rack-diagram-shell.system-warning {{ background: #171314; border-color: rgba(255,104,80,.55); box-shadow: inset 0 0 30px rgba(255,98,70,.05), 0 0 23px rgba(255,98,70,.1); }}
        .st-key-live_rack_zone .diagram-chip {{ background: #121e20; border-color: #33494c; color: #758b8d; }}
        .st-key-live_rack_zone .diagram-chip.on {{ background: #173326; color: #8bf5ab; border-color: #3c9e65; }}
        .st-key-live_rack_zone .diagram-chip.water.on {{ background: #102f38; color: #78e9ff; border-color: #238cac; }}
        .st-key-live_rack_zone .diagram-chip.light.on {{ background: #3b3518; color: #ffe879; border-color: #9e8a2c; }}
        .st-key-live_rack_zone .diagram-chip.warning.on {{ background: #3b1e1e; color: #ff8a76; border-color: #a5483a; }}
        .st-key-live_rack_zone .diagram-caption, .st-key-live_rack_zone .live-motion-label, .st-key-live_rack_zone .legend-item {{ color: #91a7a8; }}
        .st-key-live_rack_zone [data-testid="stImage"] img {{ max-height: 245px; object-fit: cover; border: 1px solid #314649; opacity: .88; }}
        .st-key-live_rack_zone .sensor-reading {{ background: #121e20; border-color: #304549; }}
        .st-key-live_rack_zone .sensor-reading span {{ color: #718a8c; }}
        .st-key-live_rack_zone .sensor-reading strong {{ color: #7ef0dd; }}
        .st-key-live_output_zone .output-card {{ background: #121d1f; border-color: #314448; box-shadow: none; }}
        .st-key-live_output_zone .output-label {{ color: #7f9698; }}
        .st-key-live_output_zone .output-value {{ color: #edf7f3; font-family: Arial, sans-serif; font-size: 1.25rem; }}
        .st-key-live_output_zone .output-detail {{ color: #71898a; }}
        .st-key-live_output_zone .output-card.active-blue {{ background: #102d35; border-color: rgba(35,215,255,.42); box-shadow: 0 0 15px rgba(35,215,255,.08); }}
        .st-key-live_output_zone .output-card.active-yellow {{ background: #342f16; border-color: rgba(255,229,104,.42); box-shadow: 0 0 15px rgba(255,229,104,.07); }}
        .st-key-live_output_zone .output-card.active-purple {{ background: #1b3028; border-color: rgba(93,242,140,.42); box-shadow: 0 0 15px rgba(93,242,140,.07); }}
        .st-key-live_output_zone .cluster-note {{ background: #10282e; border-color: rgba(35,215,255,.22); color: #8cb9c1; }}
        .st-key-live_output_zone .status-badge {{ background: #132b25; border-color: #2e7655; color: #76eaa1; }}

        .learning-path {{ display: flex; flex-direction: column; gap: .55rem; }}
        .learning-row {{ display: grid; grid-template-columns: 58px 1fr; gap: .8rem; }}
        .learning-index {{ display: flex; align-items: center; justify-content: center; border-radius: 14px; background: var(--green); color: white; font-family: Georgia, serif; font-size: 1.3rem; }}
        .learning-copy {{ padding: 1.15rem 1.3rem; border-radius: 15px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); }}
        .learning-copy strong {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.15rem; }}
        .learning-copy p {{ color: var(--muted); font-size: .82rem; line-height: 1.6; margin: .35rem 0 0; }}

        .stTabs [data-baseweb="tab-list"] {{ gap: .35rem; background: #e8f3eb; padding: .45rem; border-radius: 14px; border: 1px solid rgba(11,73,53,.12); }}
        .stTabs [data-baseweb="tab"] {{ height: 47px; border-radius: 10px; color: #45665a !important; font-weight: 800; }}
        .stTabs [data-baseweb="tab"] * {{ color: #45665a !important; }}
        .stTabs [aria-selected="true"] {{ background: var(--deep) !important; box-shadow: 0 7px 18px rgba(11,73,53,.18); }}
        .stTabs [aria-selected="true"] * {{ color: #ffffff !important; }}
        .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

        div[data-testid="stButton"] > button {{ min-height: 58px; width: 100%; border-radius: 13px; border: 1px solid rgba(11,73,53,.15); background: var(--paper); color: var(--deep); font-weight: 800; }}
        div[data-testid="stButton"] > button:hover {{ border-color: var(--green); color: var(--green); box-shadow: 0 9px 20px rgba(11,73,53,.10); transform: translateY(-1px); }}
        [data-testid="stVerticalBlockBorderWrapper"] {{ background: rgba(255,253,248,.95); border: 1px solid rgba(11,73,53,.12) !important; border-radius: 20px; box-shadow: 0 15px 38px rgba(11,73,53,.07); padding: .4rem; }}
        [data-testid="stExpander"] {{ background: #f8fcf9; border-color: rgba(11,73,53,.13); border-radius: 12px; }}
        [data-testid="stSlider"] [role="slider"] {{ background-color: var(--green); border-color: white; }}

        .status-row {{ display: flex; flex-wrap: wrap; gap: .5rem; margin: .8rem 0 1.3rem; }}
        .status-badge {{ padding: .45rem .7rem; border-radius: 999px; background: var(--mint); border: 1px solid rgba(22,132,91,.2); color: var(--deep); font-size: .7rem; font-weight: 800; }}
        .rack-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: .7rem; }}
        .rack-header strong {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.25rem; }}
        .mode-chip {{ padding: .35rem .65rem; border-radius: 999px; color: white; background: var(--green); font-size: .7rem; font-weight: 900; }}
        [data-testid="stImage"] img {{ border-radius: 13px; }}
        .rack-diagram-shell {{ padding: .65rem; border-radius: 18px; background: linear-gradient(145deg, #ffffff, #edf8f2); border: 1px solid rgba(11,73,53,.13); box-shadow: inset 0 0 0 1px rgba(255,255,255,.8), 0 14px 32px rgba(11,73,53,.08); transition: border-color .25s ease, background .25s ease; }}
        .rack-diagram-shell.system-warning {{ background: linear-gradient(145deg, #ffffff, #fff5ee); border-color: rgba(216,92,63,.28); }}
        .rack-svg {{ width: 100%; height: auto; display: block; }}
        .device-active {{ animation: fanSpin 2.8s linear infinite; transform-box: view-box; transform-origin: 625px 225px; }}
        .nutrient-active {{ animation: nutrientPulse 1.35s ease-in-out infinite; }}
        .mist-active circle {{ animation: mistDrift 1.15s ease-in-out infinite alternate; filter: drop-shadow(0 0 4px rgba(47,128,201,.8)); }}
        .irrigation-active {{ filter: drop-shadow(0 0 5px rgba(47,128,201,.75)); animation: waterPulse 1.4s ease-in-out infinite; }}
        .led-high {{ animation: ledPulse 1.5s ease-in-out infinite; }}
        .tank-warning {{ animation: warningPulse .95s ease-in-out infinite; filter: drop-shadow(0 0 9px rgba(200,76,67,.55)); }}
        .diagram-status {{ display: flex; flex-wrap: wrap; justify-content: center; gap: .4rem; padding: .3rem .2rem .7rem; }}
        .diagram-chip {{ display: inline-flex; align-items: center; gap: .35rem; padding: .35rem .55rem; border-radius: 999px; background: #f1f5f3; border: 1px solid rgba(11,73,53,.1); color: #71847c; font-size: .64rem; font-weight: 800; }}
        .diagram-chip i {{ width: 7px; height: 7px; border-radius: 50%; background: #a9b8b2; }}
        .diagram-chip.on {{ color: var(--deep); background: var(--mint); border-color: rgba(22,132,91,.23); }}
        .diagram-chip.on i {{ background: var(--green); box-shadow: 0 0 0 4px rgba(22,132,91,.10); }}
        .diagram-chip.water.on {{ background: var(--blue-soft); color: #245f89; border-color: rgba(47,128,201,.22); }}
        .diagram-chip.water.on i {{ background: var(--blue); box-shadow: 0 0 0 4px rgba(47,128,201,.10); }}
        .diagram-chip.light.on {{ background: var(--yellow-soft); color: #856207; border-color: rgba(233,185,73,.26); }}
        .diagram-chip.light.on i {{ background: var(--yellow); box-shadow: 0 0 0 4px rgba(233,185,73,.12); }}
        .diagram-chip.warning.on {{ background: #ffebe4; color: #a4482e; border-color: rgba(200,76,67,.24); }}
        .diagram-chip.warning.on i {{ background: var(--red); box-shadow: 0 0 0 4px rgba(200,76,67,.10); }}
        .diagram-caption {{ color: var(--muted); text-align: center; font-size: .78rem; line-height: 1.55; margin: .75rem .4rem .2rem; }}
        .diagram-legend {{ display: flex; flex-wrap: wrap; justify-content: center; gap: .38rem; margin: .55rem 0 .2rem; }}
        .legend-item {{ display: inline-flex; align-items: center; gap: .3rem; color: var(--muted); font-size: .62rem; }}
        .legend-swatch {{ width: 12px; height: 5px; border-radius: 3px; background: var(--green); }}
        .legend-swatch.tray {{ background:#d9eee1; border:1px solid #83c9a1; }}
        .legend-swatch.plant {{ width:9px; height:9px; border-radius:50%; background:#4dae70; }}
        .legend-swatch.led {{ background:var(--yellow); }}
        .legend-swatch.water {{ background:var(--blue); }}
        .legend-swatch.mist {{ background:#8fcceb; }}
        .legend-swatch.fan {{ width:9px; height:9px; border:2px solid var(--blue); border-radius:50%; background:white; }}
        .legend-swatch.tank {{ width:9px; height:11px; background:#54aee4; }}
        .legend-swatch.pump {{ width:9px; height:9px; background:#8b67b5; }}
        .legend-swatch.sensor {{ width:9px; height:9px; border-radius:50%; background:white; border:2px solid var(--green); }}
        @keyframes fanSpin {{ to {{ transform: rotate(360deg); }} }}
        @keyframes nutrientPulse {{ 0%,100% {{ opacity:.82; filter:none; }} 50% {{ opacity:1; filter:drop-shadow(0 0 9px rgba(22,132,91,.7)); }} }}
        @keyframes waterPulse {{ 0%,100% {{ opacity:.76; }} 50% {{ opacity:1; }} }}
        @keyframes ledPulse {{ 0%,100% {{ opacity:.82; }} 50% {{ opacity:1; filter:drop-shadow(0 0 7px rgba(233,185,73,.8)); }} }}
        @keyframes mistDrift {{ from {{ transform: translateY(0); opacity:.55; }} to {{ transform: translateY(5px); opacity:1; }} }}
        @keyframes warningPulse {{ 0%,100% {{ opacity:.78; }} 50% {{ opacity:1; }} }}
        .sensor-rail {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .45rem; margin-top: .7rem; }}
        .sensor-reading {{ padding: .7rem; border-radius: 10px; background: #f2f8f4; border: 1px solid rgba(11,73,53,.1); text-align: center; }}
        .sensor-reading span {{ display: block; color: var(--muted); font-size: .62rem; text-transform: uppercase; letter-spacing: .08em; }}
        .sensor-reading strong {{ color: var(--deep); font-size: .9rem; }}

        .output-card {{ position: relative; padding: 1rem 1.15rem; border-radius: 14px; background: var(--paper); border: 1px solid rgba(11,73,53,.11); margin-bottom: .6rem; overflow: hidden; }}
        .output-card::before {{ content: ''; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--green); }}
        .output-card.blue::before {{ background: var(--blue); }}
        .output-card.yellow::before {{ background: var(--yellow); }}
        .output-card.warning::before {{ background: var(--orange); }}
        .output-card.danger::before {{ background: var(--red); }}
        .output-card.active-blue {{ background: #f3faff; border-color: rgba(47,128,201,.3); box-shadow: 0 8px 20px rgba(47,128,201,.11); }}
        .output-card.active-blue::before {{ background: var(--blue); }}
        .output-card.active-yellow {{ background: #fffbee; border-color: rgba(233,185,73,.38); box-shadow: 0 8px 20px rgba(233,185,73,.12); }}
        .output-card.active-yellow::before {{ background: var(--yellow); }}
        .output-card.active-purple {{ background: #faf7ff; border-color: rgba(128,98,166,.3); box-shadow: 0 8px 20px rgba(128,98,166,.11); }}
        .output-card.active-purple::before {{ background: #8062a6; }}
        .output-label {{ color: var(--muted); font-size: .66rem; font-weight: 900; letter-spacing: .11em; text-transform: uppercase; }}
        .output-value {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.5rem; margin: .18rem 0; }}
        .output-detail {{ color: var(--muted); font-size: .72rem; }}
        .alert-card {{ padding: 1.1rem; border-radius: 14px; background: #fff2eb; border: 1px solid rgba(223,120,69,.24); color: #8c4527; line-height: 1.55; }}

        .mode-card {{ overflow: hidden; min-height: 275px; }}
        .mode-card img {{ width: 100%; display: block; }}
        .mode-card-copy {{ padding: 1.15rem; }}
        .mode-card-copy h3 {{ color: var(--deep); font-family: Georgia, serif; margin: 0 0 .4rem; font-size: 1.25rem; }}
        .mode-card-copy p {{ color: var(--muted); font-size: .8rem; line-height: 1.55; margin: .3rem 0; }}
        .action-tags {{ display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .7rem; }}
        .action-tag {{ padding: .28rem .48rem; border-radius: 6px; background: var(--mint); color: var(--deep); font-size: .66rem; font-weight: 800; }}
        .action-tag.water {{ background: var(--blue-soft); color: #24628f; }}
        .action-tag.light {{ background: var(--yellow-soft); color: #8e6907; }}
        .action-tag.alert {{ background: #ffebe4; color: #a34f31; }}
        .scenario-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; }}
        .scenario-card {{ min-height: 220px; padding: 1.25rem; border-radius: 18px; background: var(--paper); border: 1px solid rgba(11,73,53,.11); border-top: 5px solid var(--scenario); box-shadow: 0 12px 30px rgba(11,73,53,.06); }}
        .scenario-icon {{ width: 50px; height: 50px; border-radius: 14px; background: color-mix(in srgb, var(--scenario) 14%, white); color: var(--scenario); display: flex; align-items: center; justify-content: center; font-size: .72rem; font-weight: 900; letter-spacing: .04em; }}
        .scenario-card h3 {{ color: var(--deep); font-family: Georgia, serif; font-size: 1.22rem; margin: .7rem 0 .45rem; }}
        .scenario-problem {{ color: var(--muted); font-size: .78rem; line-height: 1.5; min-height: 38px; }}
        .scenario-actions {{ display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .75rem; }}
        .scenario-actions span {{ padding: .28rem .45rem; border-radius: 6px; background: color-mix(in srgb, var(--scenario) 11%, white); color: #35584b; font-size: .64rem; font-weight: 800; }}

        .stat-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: .65rem; margin: 1rem 0 1.4rem; }}
        .stat {{ padding: 1rem; border-radius: 14px; background: var(--paper); border: 1px solid rgba(11,73,53,.11); }}
        .stat span {{ color: var(--muted); font-size: .65rem; font-weight: 800; letter-spacing: .09em; text-transform: uppercase; }}
        .stat strong {{ display: block; color: var(--deep); font-family: Georgia, serif; font-size: 1.6rem; margin-top: .2rem; }}
        .feature-list {{ padding: 1.15rem; border-radius: 15px; background: var(--paper); border: 1px solid rgba(11,73,53,.11); }}
        .feature-tag {{ display: inline-block; margin: .2rem; padding: .34rem .55rem; border-radius: 6px; background: var(--mint); color: var(--deep); font-family: monospace; font-size: .7rem; }}
        .chart-caption {{ color: var(--muted); font-size: .78rem; line-height: 1.55; margin: -.4rem .2rem 1rem; }}

        .connection-flow {{ display: grid; grid-template-columns: repeat(11, auto); gap: .42rem; align-items: center; }}
        .connection-node {{ min-height: 120px; padding: 1rem; border-radius: 14px; background: var(--paper); border: 1px solid rgba(11,73,53,.12); }}
        .connection-node strong {{ display: block; color: var(--deep); margin-bottom: .4rem; }}
        .connection-node span {{ color: var(--muted); font-size: .72rem; line-height: 1.45; }}
        .connection-arrow {{ color: var(--blue); font-size: 1.2rem; font-weight: 900; }}
        .node-red-flow {{ display: grid; grid-template-columns: repeat(13, auto); gap: .42rem; align-items: center; margin: 1rem 0 1.4rem; }}
        .nr-node {{ min-height: 112px; min-width: 128px; padding: .85rem; border-radius: 9px; border: 1px solid rgba(0,0,0,.18); box-shadow: 0 5px 13px rgba(0,0,0,.09); position: relative; }}
        .nr-node::before {{ content: ''; position: absolute; left: 7px; top: 50%; width: 8px; height: 8px; transform: translateY(-50%); border-radius: 50%; background: rgba(0,0,0,.28); }}
        .nr-node strong {{ display: block; color: #20352e; font-size: .78rem; margin: .1rem 0 .45rem .65rem; }}
        .nr-node span {{ display: block; color: #53665f; font-size: .65rem; line-height: 1.4; margin-left: .65rem; }}
        .nr-inject {{ background:#d8d8d8; }} .nr-function {{ background:#f3df9a; }} .nr-http {{ background:#c8dfeb; }}
        .nr-ml {{ background:#d6eadc; }} .nr-dashboard {{ background:#d7c8e8; }} .nr-output {{ background:#f2c8be; }}
        .nr-wire {{ color:#667a72; font-size:1.2rem; font-weight:900; }}
        .node-red-note {{ padding: 1.15rem 1.3rem; border-radius: 14px; background:#f4f1f7; border:1px solid rgba(118,85,162,.18); color:#5b4b6b; line-height:1.65; }}
        .impact-panel {{ margin-top: 3rem; padding: 2.4rem; border-radius: 25px; background: linear-gradient(120deg, #dff3e7, #e5f3ff 64%, #fff5ce); border: 1px solid rgba(11,73,53,.14); }}
        .impact-panel h2 {{ color: var(--deep); font-family: Georgia, serif; font-weight: 500; font-size: 2.2rem; margin: .35rem 0 .6rem; }}
        .impact-panel p {{ color: #436458; max-width: 900px; line-height: 1.7; }}
        .impact-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin-top: 1.2rem; }}
        .impact-card {{ padding: 1rem; border-radius: 13px; background: rgba(255,255,255,.72); border: 1px solid rgba(11,73,53,.11); }}
        .impact-card strong {{ color: var(--deep); display: block; margin-bottom: .3rem; }}
        .impact-card span {{ color: var(--muted); font-size: .78rem; }}
        [data-testid="stDataFrame"] {{ border: 1px solid rgba(11,73,53,.12); border-radius: 13px; overflow: hidden; }}

        @media (max-width: 950px) {{
            .block-container {{ padding: 1.2rem; }}
            .hero {{ padding: 2rem; }}
            .hero-layout {{ grid-template-columns: 1fr; }}
            .hero-preview {{ min-height: 190px; }}
            .problem-grid, .sensor-grid, .component-grid, .mode-grid, .scenario-grid, .workflow, .impact-cards, .ml-story-grid, .decision-flow, .preset-guide {{ grid-template-columns: 1fr; }}
            .concept-flow, .connection-flow, .node-red-flow {{ grid-template-columns: 1fr; }}
            .flow-arrow, .workflow-arrow, .connection-arrow, .nr-wire {{ transform: rotate(90deg); text-align:center; }}
            .presentation-flow {{ flex-direction: column; overflow-x: visible; }}
            .flow-stage {{ flex-basis: auto; min-height: 0; }}
            .flow-connector-modern {{ min-height: 24px; transform: rotate(90deg); }}
            .stat-grid {{ grid-template-columns: 1fr 1fr; }}
            .sensor-rail {{ grid-template-columns: 1fr 1fr; }}
            .monitor-gauge-grid, .condition-monitor-grid {{ grid-template-columns: 1fr 1fr; }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load model and data
# -----------------------------------------------------------------------------
if not MODEL_PATH.exists():
    st.error(f"Model bundle not found: {MODEL_PATH}")
    st.stop()

bundle = get_bundle()
df = get_data()
init_state()


# -----------------------------------------------------------------------------
# 00 Hero
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-layout">
            <div>
                <div class="hero-kicker">00 / Adaptive Agricultural Research Center</div>
                <h1>Smart Vertical Farming Intelligence</h1>
                <p>An AI-assisted environmental control system for stable plant growth inside the Adaptive Agricultural Research Center.</p>
                <div class="badge-row">
                    <span class="badge">Unsupervised ML</span>
                    <span class="badge">.pkl Model</span>
                    <span class="badge">API + Node-RED + ESP32</span>
                    <span class="badge">Sensor-Based Control</span>
                    <span class="badge">El Minya / Hot-dry context</span>
                </div>
            </div>
            <div class="hero-preview" aria-label="Abstract vertical farming system preview">
                <div class="preview-line"></div>
                <div class="mini-rack">
                    <div class="preview-water"></div>
                    <div class="preview-mist"></div>
                    <div class="preview-air"></div>
                    <div class="mini-tray one"></div>
                    <div class="mini-tray two"></div>
                    <div class="mini-tray three"></div>
                    <div class="mini-tray four"></div>
                </div>
                <div class="preview-label">Water + light + air + sensing</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

motion_gif = ASSETS / "farming_motion.gif"
if motion_gif.exists():
    with st.container():
        st.image(
            str(motion_gif),
            caption="Animated preview of the smart vertical farming rack cycling through environmental states.",
            width="stretch",
        )
else:
    st.markdown(
        '<div class="motion-caption">Animated smart-farming preview: water flow, misting, airflow, and LED response.</div>',
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# 01 Why smart vertical farming
# -----------------------------------------------------------------------------
section_header(
    "01 / Why smart vertical farming?",
    "Stacked growing levels with a controlled indoor climate",
    "Vertical farming grows plants in stacked controlled levels. It helps manage water, light, temperature, humidity, nutrients, and air movement within a compact research environment.",
)
st.markdown(
    """
    <div class="concept-flow">
        <div class="concept-step"><span>Architecture</span><strong>Stacked crop production</strong><p>Multiple tray levels increase growing area while keeping plant conditions measurable and accessible.</p></div>
        <div class="flow-arrow">&#8594;</div>
        <div class="concept-step"><span>Climate control</span><strong>Stable indoor conditions</strong><p>Water, LEDs, ventilation, misting, nutrients, and sensors work together instead of operating separately.</p></div>
        <div class="flow-arrow">&#8594;</div>
        <div class="concept-step"><span>El Minya relevance</span><strong>Climate-resilient research</strong><p>In El Minya's hot climate, stable indoor growth supports crop quality, resource efficiency, and reliable agricultural experiments.</p></div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 02 System components
# -----------------------------------------------------------------------------
section_header(
    "02 / System components",
    "The physical and digital layers of the farming system",
    "The rack combines crop infrastructure, environmental devices, sensing, embedded control, and machine learning into one coordinated research platform.",
)
components = [
    ("TRAY", "Plant trays / growing levels", "Four stacked levels hold crops and increase productive area.", ""),
    ("LED", "LED grow lights", "Adjustable light strips support photosynthesis when daylight is insufficient.", "light"),
    ("PIPE", "Irrigation lines", "Blue water lines deliver controlled irrigation to each growing level.", "water"),
    ("H2O", "Water tank", "Stores irrigation water and prevents pump operation when the level is unsafe.", "water"),
    ("NPK", "Nutrient tank / pump", "Supports nutrient adjustment and flushing when EC or salinity is high.", "water"),
    ("MIST", "Misting system", "Provides evaporative cooling and humidity support during heat stress.", "water"),
    ("FAN", "Fan / ventilation", "Moves air through the rack to manage heat and excessive humidity.", ""),
    ("SENS", "Sensors", "Measure temperature, humidity, light, soil moisture, EC, pH, CO2, and water.", ""),
    ("ESP32", "ESP32 / microcontroller", "Connects physical sensor readings and actuator signals to the IoT workflow.", "control"),
    ("NODE", "Node-RED dashboard", "Coordinates messages, API requests, actuator outputs, and phone alerts.", "control"),
    ("ML", "ML model / API", "Groups the current condition and returns a readable action package.", "control"),
]
component_html = "".join(
    f'<div class="component-card {kind}"><span class="component-code">{code}</span><h3>{name}</h3><p>{text}</p></div>'
    for code, name, text, kind in components
)
st.markdown(f'<div class="component-grid">{component_html}</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 03 Live system flow
# -----------------------------------------------------------------------------
section_header(
    "03 / Live system flow",
    "How the live system works",
    "Follow one sensor reading from the growing rack to an AI-based decision and a physical control response.",
)
live_flow_steps = [
    ("SENS", "Sensor readings", ["temperature", "humidity", "light", "soil moisture", "EC / salinity", "pH", "water tank level"], ""),
    ("IOT", "ESP32 / Node-RED", ["reads or simulates values", "prepares a JSON payload"], "control"),
    ("API", "Flask API", ["receives the payload", "sends values to the saved model bundle"], "blue"),
    ("PKL", "Saved .pkl model", ["scaler", "K-Means clustering model", "cluster-to-condition mapping", "action rules"], "yellow"),
    ("MODE", "Predicted condition mode", ["Normal Growth", "Heat Stress", "Dry Soil", "Low Light", "High Salinity", "High Humidity", "Low Water"], ""),
    ("ACT", "Control actions", ["fan", "misting", "irrigation", "LED", "nutrient pump", "phone alert"], "blue"),
    ("UI", "Dashboard + control output", ["live SVG rack updates", "action cards update", "Node-RED / devices receive outputs"], "control"),
]
live_flow_parts = []
for index, (icon, title, details, tone) in enumerate(live_flow_steps):
    detail_html = "".join(f"<li>{detail}</li>" for detail in details)
    live_flow_parts.append(
        f'<div class="flow-stage {tone}"><span class="flow-stage-icon">{icon}</span>'
        f'<h3>{title}</h3><ul>{detail_html}</ul></div>'
    )
    if index < len(live_flow_steps) - 1:
        live_flow_parts.append('<div class="flow-connector-modern">&#8594;</div>')
st.markdown(
    f'<div class="presentation-flow">{"".join(live_flow_parts)}</div>'
    '<div class="flow-caption">The live workflow connects sensor data to AI-based condition detection and control actions.</div>',
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Interactive sections
# -----------------------------------------------------------------------------
tab_live, tab_modes, tab_ai, tab_connection, tab_evidence = st.tabs(
    ["04 Live Demo", "05 Condition Scenarios", "06 AI Workflow", "07 Node-RED Flow", "08 Data + Analytics"]
)


with tab_live:
    section_header(
        "04 / Live demo",
        "Test the growing environment in real time",
        "Choose a preset or move the sliders. The model identifies the growing condition and updates the rack devices and control actions.",
    )
    st.markdown(
        '<div class="live-control-intro"><strong>Live model connection.</strong> The current sensor values are sent to the trained model bundle. '
        'The model returns a condition mode, cluster ID, confidence, and control actions; the rack visual then updates from those actions.</div>',
        unsafe_allow_html=True,
    )

    preset_guide = [
        ("Normal Growth", "calm / normal rack state", "#16845b"),
        ("Heat Stress", "fan, misting, and irrigation ON", "#d85c3f"),
        ("Dry Soil", "irrigation clearly ON", "#b7793d"),
        ("Low Light", "LED lighting clearly ON", "#d9aa2b"),
        ("High Salinity", "nutrient pump clearly ON", "#39a8bd"),
        ("High Humidity", "fan ON and misting OFF", "#318db4"),
        ("Low Water", "tank warning clearly visible", "#527fc4"),
    ]
    preset_guide_html = "".join(
        f'<div class="preset-guide-item" style="--guide:{color};"><strong>{name}</strong><span>{response}</span></div>'
        for name, response, color in preset_guide
    )
    st.markdown(
        f'<div class="preset-guide-title">Preset response guide</div><div class="preset-guide">{preset_guide_html}</div>',
        unsafe_allow_html=True,
    )

    left, middle, right = st.columns([1.05, 1.65, 1.0], gap="large")

    with left:
        with st.container(border=True, key="live_sensor_zone"):
            st.markdown('<div class="live-console-title">Live sensor inputs</div>', unsafe_allow_html=True)
            gauges = [
                sensor_gauge("Temperature", st.session_state.vf_inputs["temperature"], "C", 12, 45, "#ff8b5e" if st.session_state.vf_inputs["temperature"] >= 34 else "#70ef98"),
                sensor_gauge("Humidity", st.session_state.vf_inputs["humidity"], "%", 20, 98, "#ff8b5e" if st.session_state.vf_inputs["humidity"] >= 82 else "#23d7ff"),
                sensor_gauge("Soil moisture", st.session_state.vf_inputs["soil_moisture"], "%", 5, 95, "#ff8b5e" if st.session_state.vf_inputs["soil_moisture"] < 30 else "#70ef98"),
                sensor_gauge("Light level", st.session_state.vf_inputs["light_lux"], "lux", 500, 18000, "#ffe568" if st.session_state.vf_inputs["light_lux"] < 5000 else "#23d7ff"),
            ]
            st.markdown(f'<div class="monitor-gauge-grid">{"".join(gauges)}</div>', unsafe_allow_html=True)
            st.markdown("### Condition presets")
            preset_columns = st.columns(2, gap="small")
            for index, preset_name in enumerate(PRESETS):
                with preset_columns[index % 2]:
                    if st.button(preset_name, key=f"vf_preset_{preset_name}"):
                        set_preset(preset_name)
                        st.rerun()
            st.markdown(
                f'<div class="status-row"><span class="status-badge">Active: {st.session_state.vf_preset}</span>'
                '<span class="status-badge">Live prediction active</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown("---")
            st.markdown("### Sensor inputs")
            sensor_slider("Temperature (C)", "temperature", 12, 45)
            sensor_slider("Humidity (%)", "humidity", 20, 98)
            sensor_slider("Light level (lux)", "light_lux", 500, 18000, step=100)
            sensor_slider("Radiation (W/m2)", "radiation", 40, 1000, step=10)
            sensor_slider("Soil moisture (%)", "soil_moisture", 5, 95)
            sensor_slider("Water tank level (%)", "water_level", 3, 100)
            sensor_slider("EC / salinity", "ec_salinity", 0.4, 5.5, step=0.1)
            with st.expander("Advanced crop and rack values"):
                sensor_slider("pH", "ph", 4.8, 8.5, step=0.1)
                sensor_slider("CO2 (ppm)", "co2", 350, 1200, step=10)
                sensor_slider("Rack level", "rack_level", 1, 4)
                sensor_slider("Tray position", "tray_position", 1, 6)
                sensor_slider("Plant density", "plant_density", 0.45, 1.0, step=0.01)
                sensor_slider("Month", "month", 1, 12)
                sensor_slider("Hour", "hour", 6, 22)

    result = predict_vertical_farming(st.session_state.vf_inputs, bundle=bundle)
    mode = result["condition_mode"]
    actions = result["actions"]
    mode_color = MODE_COLORS.get(mode, COLORS["green"])

    with middle:
        with st.container(border=True, key="live_rack_zone"):
            st.markdown(
                f'<div class="rack-header"><strong>Smart farming rack</strong><span class="mode-chip" style="background:{mode_color};">{mode_title(mode)}</span></div>',
                unsafe_allow_html=True,
            )
            st.html(build_rack_diagram(st.session_state.vf_inputs, actions, mode))
            st.markdown(
                '<div class="diagram-caption">Live rack diagram updated from the ML prediction.</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="diagram-legend">
                    <span class="legend-item"><i class="legend-swatch tray"></i>Trays</span>
                    <span class="legend-item"><i class="legend-swatch plant"></i>Plants</span>
                    <span class="legend-item"><i class="legend-swatch led"></i>LED lines</span>
                    <span class="legend-item"><i class="legend-swatch water"></i>Irrigation</span>
                    <span class="legend-item"><i class="legend-swatch mist"></i>Misting</span>
                    <span class="legend-item"><i class="legend-swatch fan"></i>Fan</span>
                    <span class="legend-item"><i class="legend-swatch tank"></i>Tank</span>
                    <span class="legend-item"><i class="legend-swatch pump"></i>Pump</span>
                    <span class="legend-item"><i class="legend-swatch sensor"></i>Active sensors / devices</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if motion_gif.exists():
                st.markdown("#### Animated condition preview")
                st.image(str(motion_gif), width="stretch")
                st.markdown(
                    '<div class="live-motion-label">The GIF is an animated preview; the live rack above changes according to the current model prediction.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Animated rack preview is unavailable. The live ML-driven diagram remains active above.")
            st.markdown(
                f"""
                <div class="sensor-rail">
                    <div class="sensor-reading"><span>Temperature</span><strong>{st.session_state.vf_inputs['temperature']} C</strong></div>
                    <div class="sensor-reading"><span>Humidity</span><strong>{st.session_state.vf_inputs['humidity']}%</strong></div>
                    <div class="sensor-reading"><span>Soil</span><strong>{st.session_state.vf_inputs['soil_moisture']}%</strong></div>
                    <div class="sensor-reading"><span>Water</span><strong>{st.session_state.vf_inputs['water_level']}%</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True, key="live_output_zone"):
            st.markdown('<div class="live-console-title">Prediction + control outputs</div>', unsafe_allow_html=True)
            condition_modes = ["normal_growth", "heat_stress", "dry_soil", "low_light", "high_salinity", "high_humidity", "low_water"]
            condition_html = "".join(
                f'<div class="condition-monitor-chip {"active" if condition == mode else ""}" '
                f'style="--mode-color:{MODE_COLORS[condition]};">{mode_title(condition)}</div>'
                for condition in condition_modes
            )
            st.markdown(f'<div class="condition-monitor-grid">{condition_html}</div>', unsafe_allow_html=True)
            output_card("Predicted mode", mode_title(mode), "K-Means condition label", "warning" if mode != "normal_growth" else "green")
            output_card("Cluster ID", f"#{result['cluster']}", f"Technical K-Means group / confidence {result['confidence']:.0%}")
            st.markdown(
                '<div class="cluster-note">The cluster ID is the numeric group found by K-Means. The important presentation result is the readable condition mode and its control response.</div>',
                unsafe_allow_html=True,
            )
            output_card("Confidence", f"{result['confidence']:.0%}", "Distance-based presentation score", "blue")
            output_card("Fan", action_value(actions["fan"]), "Ventilation control", "active-blue" if actions["fan"] else "green")
            output_card("Misting", action_value(actions["misting"]), "Evaporative cooling", "active-blue" if actions["misting"] else "green")
            irrigation_active = str(actions["irrigation_level"]).upper() not in {"STOP", "OFF"}
            output_card("Irrigation", actions["irrigation_level"], f"{actions['irrigation_seconds']} seconds", "active-blue" if irrigation_active else "danger")
            output_card("LED", actions["led_level"], "Grow-light intensity", "active-yellow" if str(actions["led_level"]).upper() == "HIGH" else "green")
            output_card("Nutrient pump", action_value(actions["nutrient_pump"]), "Nutrient adjustment", "active-purple" if actions["nutrient_pump"] else "green")
            output_card("Phone alert", actions["phone_alert"], "Operator notification", "warning" if mode != "normal_growth" else "green")
            output_card("API status", "READY", "/predict_vertical_farming", "blue")
            output_card("Model file", "LOADED", "vertical_farming_model_bundle.pkl", "green")
            st.markdown(
                """
                <div class="status-row">
                    <span class="status-badge">API status: ready</span>
                    <span class="status-badge">vertical_farming_model_bundle.pkl</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


with tab_modes:
    section_header(
        "05 / Condition scenarios",
        "Seven conditions at a glance",
        "Each visual card shows the key sensor problem and the main control response.",
    )
    scenario_details = {
        "normal_growth": ("OK", "Balanced readings", "#16845b"),
        "heat_stress": ("HOT", "High temperature + radiation", "#d85c3f"),
        "dry_soil": ("DRY", "Low soil moisture", "#b7793d"),
        "low_light": ("LUX", "Insufficient grow light", "#d9aa2b"),
        "high_salinity": ("EC", "High EC / salt concentration", "#39a8bd"),
        "high_humidity": ("RH", "Excess air humidity", "#318db4"),
        "low_water": ("H2O", "Tank level is critical", "#527fc4"),
    }
    scenario_cards = []
    for mode_name in ["normal_growth", "heat_stress", "dry_soil", "low_light", "high_salinity", "high_humidity", "low_water"]:
        rule = bundle["action_rules"][mode_name]
        icon, problem, accent = scenario_details[mode_name]
        active_tags = []
        if rule["fan"]:
            active_tags.append("Fan ON")
        if rule["misting"]:
            active_tags.append("Misting ON")
        active_tags.append(f'Irrigation {rule["irrigation_level"]}')
        active_tags.append(f'LED {rule["led_level"]}')
        if rule["nutrient_pump"]:
            active_tags.append("Nutrient pump ON")
        active_tags.append("Phone alert")
        tag_html = "".join(f"<span>{tag}</span>" for tag in active_tags)
        scenario_cards.append(
            f'<div class="scenario-card" style="--scenario:{accent};"><div class="scenario-icon">{icon}</div>'
            f'<h3>{mode_title(mode_name)}</h3><div class="scenario-problem">{problem}</div>'
            f'<div class="scenario-actions">{tag_html}</div></div>'
        )
    st.markdown(f'<div class="scenario-grid">{"".join(scenario_cards)}</div>', unsafe_allow_html=True)


with tab_ai:
    section_header(
        "06 / AI training flow",
        "Why clustering is used",
        "The system discovers recurring environmental patterns first, then translates each cluster into a readable growing condition and control response.",
    )
    ml_story_cards = [
        ("UNSUP", "Why unsupervised learning", "The goal is to group sensor readings into condition modes. Unlike the louvre system, farming does not predict a fixed facade angle for each row.", ["No fixed target", "Pattern discovery", "Sensor groups"], ""),
        ("K-MEANS", "Why K-Means clustering", "K-Means groups similar readings. Each numeric cluster is then interpreted as heat stress, dry soil, low light, high salinity, high humidity, low water, or normal growth.", ["Similarity", "Cluster centers", "Seven conditions"], "blue"),
        ("INPUT", "What the model reads", "Fourteen physical, crop, rack, and time values describe the current growing environment.", ["temperature", "humidity", "light", "radiation", "soil moisture", "water level", "EC", "pH", "CO2", "rack", "tray", "density", "month", "hour"], "yellow"),
        ("OUTPUT", "What the model returns", "The cluster is translated into a condition mode, cluster ID, and a complete control-action package.", ["condition mode", "cluster ID", "fan", "misting", "irrigation", "LED", "nutrient pump", "phone alert"], "blue"),
        ("RULES", "Why readable rules are included", "A Decision Tree surrogate explains difficult clusters as threshold-style logic, making the result easier to justify to a jury.", ["Readable thresholds", "Cluster explanation", "Jury clarity"], "control"),
        ("PKL", "Saved intelligence + API", "The bundle stores the scaler, K-Means model, cluster mapping, action rules, feature names, and metrics. farming_api.py loads it once and serves live results.", ["scaler", "kmeans", "cluster_mode_map", "action_rules", "features", "metrics"], "yellow"),
    ]
    ml_story_html = "".join(
        f'<div class="ml-story-card {tone}"><span class="component-code">{icon}</span><h3>{title}</h3><p>{text}</p>'
        f'<div class="ml-mini-tags">{"".join(f"<span>{tag}</span>" for tag in tags)}</div></div>'
        for icon, title, text, tags, tone in ml_story_cards
    )
    st.markdown(f'<div class="ml-story-grid">{ml_story_html}</div>', unsafe_allow_html=True)

    decision_steps = [
        ("01", "Sensor readings"),
        ("02", "K-Means cluster"),
        ("03", "Condition mode"),
        ("04", "Action rules"),
        ("05", "API response"),
        ("06", "Dashboard / Node-RED / ESP32"),
    ]
    decision_parts = []
    for index, (number, title) in enumerate(decision_steps):
        decision_parts.append(f'<div class="decision-step"><span>STEP {number}</span><strong>{title}</strong></div>')
        if index < len(decision_steps) - 1:
            decision_parts.append('<div class="workflow-arrow">&#8594;</div>')
    st.markdown(f'<div class="decision-flow">{"".join(decision_parts)}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="workflow-note"><strong>Cluster ID versus condition mode.</strong> The cluster ID is mainly a technical numeric group. After clustering, each group is interpreted and mapped to a readable growing condition and a set of control actions.</div>',
        unsafe_allow_html=True,
    )

    section_header(
        "06B / Model development",
        "How the AI model was built",
        "The training pipeline prepares the environmental dataset, discovers clusters, names them, maps actions, and saves the complete bundle for deployment.",
    )
    training_flow_steps = [
        ("DATA", "Environmental data generation", ["simulated rack readings", "sensor logic"], ""),
        ("CSV", "CSV dataset", ["exported training dataset"], "blue"),
        ("PREP", "Preprocessing", ["clean values", "select features", "scale inputs if needed"], "control"),
        ("KM", "K-Means clustering", ["groups similar environmental states"], "yellow"),
        ("READ", "Cluster interpretation", ["understand each cluster's meaning"], ""),
        ("NAME", "Condition naming", ["Normal Growth", "Heat Stress", "Dry Soil", "Low Light", "High Salinity", "High Humidity", "Low Water"], "blue"),
        ("RULE", "Action mapping", ["define the actions each condition should trigger"], "control"),
        ("PKL", "Save .pkl bundle", ["scaler", "K-Means model", "cluster mapping", "action logic"], "yellow"),
        ("API", "Use in Flask API", ["API loads the .pkl bundle", "serves live prediction"], "blue"),
    ]
    training_flow_parts = []
    for index, (icon, title, details, tone) in enumerate(training_flow_steps):
        detail_html = "".join(f"<li>{detail}</li>" for detail in details)
        training_flow_parts.append(
            f'<div class="flow-stage {tone}"><span class="flow-stage-icon">{icon}</span>'
            f'<h3>{title}</h3><ul>{detail_html}</ul></div>'
        )
        if index < len(training_flow_steps) - 1:
            training_flow_parts.append('<div class="flow-connector-modern">&#8594;</div>')
    st.markdown(
        f'<div class="presentation-flow">{"".join(training_flow_parts)}</div>'
        '<div class="flow-caption">The <code>.pkl</code> file is the saved intelligence of the system. The API loads it and uses it for live prediction.</div>'
        '<div class="workflow-note"><strong>Readable intelligence.</strong> A Decision Tree surrogate explains the discovered clusters as threshold-style rules, while K-Means remains the source of the live condition prediction.</div>',
        unsafe_allow_html=True,
    )

    section_header(
        "06C / Control logic",
        "Why These Control Thresholds?",
        "The prototype uses simplified controlled-environment agriculture ranges. Each setpoint can be tuned later for crop species, growth stage, substrate, and measured rack performance.",
    )
    threshold_cards = [
        ("FAN", "Heat / humidity", "Fan responds above about 31.5 C with strong radiation, or above about 77% RH.", ""),
        ("MIST", "Evaporative cooling", "Misting supports heat control but stays OFF when humidity is already high.", "water"),
        ("H2O", "Irrigation", "Soil moisture below about 34% triggers stronger irrigation; low tank level stops it.", "water"),
        ("LED", "Grow lighting", "Light below about 6,200 lux indicates supplemental LED demand in this sensor prototype.", "light"),
        ("EC", "Salinity", "EC/salinity above about 2.9 triggers flushing and nutrient/water adjustment.", "water"),
        ("pH", "Nutrient availability", "A general hydroponic monitoring range near pH 5.5-6.5 is shown for later crop tuning.", "control"),
        ("RH", "Humidity", "High humidity activates ventilation and disables misting to support drying.", "water"),
        ("TANK", "Water reserve", "Below about 32%, irrigation stops and the operator receives a refill warning.", "control"),
    ]
    threshold_html = "".join(
        f'<div class="component-card {kind}"><span class="component-code">{code}</span><h3>{title}</h3><p>{text}</p></div>'
        for code, title, text, kind in threshold_cards
    )
    st.markdown(f'<div class="component-grid">{threshold_html}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="workflow-note"><strong>Reference basis.</strong> These are transparent research-prototype setpoints based on controlled-environment agriculture guidance, not universal crop prescriptions. Full source table: <code>references/plant_threshold_references.md</code>.</div>',
        unsafe_allow_html=True,
    )


with tab_evidence:
    section_header(
        "08 / Data evidence and analytics",
        "The evidence behind the seven condition modes",
        "Dataset scale, model metrics, cluster counts, and interactive sensor relationships in one place.",
    )
    metrics = bundle.get("metrics", {})
    section_header(
        "08A / Clustering evaluation",
        "K-Means Evaluation + Why This Model",
        "K-Means is evaluated statistically across k=2 to k=10, then interpreted against the seven readable growing conditions used by the research system.",
    )
    evaluation_stats = st.columns(5, gap="small")
    evaluation_values = [
        ("Selected k", metrics.get("n_clusters", 7)),
        ("Silhouette", f"{metrics.get('silhouette_score', 0):.3f}"),
        ("Inertia", f"{metrics.get('inertia', 0):,.0f}"),
        ("Adjusted Rand", "N/A" if metrics.get("adjusted_rand_index") is None else f"{metrics['adjusted_rand_index']:.3f}"),
        ("Mapped agreement", "N/A" if metrics.get("mapped_cluster_agreement") is None else f"{metrics['mapped_cluster_agreement']:.1%}"),
    ]
    for column, (label, value) in zip(evaluation_stats, evaluation_values):
        with column:
            st.markdown(f'<div class="stat"><span>{label}</span><strong>{value}</strong></div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="workflow-note"><strong>Why k=7?</strong> {metrics.get("why_k_7", "Seven clusters correspond to the seven interpretable operating conditions while preserving an unsupervised pattern-discovery workflow.")}</div>',
        unsafe_allow_html=True,
    )
    k_comparison = pd.DataFrame(metrics.get("k_comparison", []))
    if not k_comparison.empty:
        inertia_fig = go.Figure()
        inertia_fig.add_trace(go.Scatter(
            x=k_comparison["k"], y=k_comparison["inertia"], mode="lines+markers",
            name="Inertia", line=dict(color=COLORS["blue"], width=3),
        ))
        inertia_fig.add_vline(x=7, line_dash="dot", line_color=COLORS["orange"], annotation_text="Selected k=7")
        inertia_fig.update_layout(title="Elbow Method: Inertia for k=2 to 10", showlegend=False)
        inertia_fig.update_xaxes(title="Number of clusters (k)", dtick=1)
        inertia_fig.update_yaxes(title="Inertia")
        chart_theme(inertia_fig, height=380)

        silhouette_fig = go.Figure()
        silhouette_fig.add_trace(go.Scatter(
            x=k_comparison["k"], y=k_comparison["silhouette_score"], mode="lines+markers",
            name="Silhouette", line=dict(color=COLORS["green"], width=3),
        ))
        silhouette_fig.add_vline(x=7, line_dash="dot", line_color=COLORS["orange"], annotation_text="Selected k=7")
        silhouette_fig.update_layout(title="Cluster Separation: Silhouette Score", showlegend=False)
        silhouette_fig.update_xaxes(title="Number of clusters (k)", dtick=1)
        silhouette_fig.update_yaxes(title="Silhouette score")
        chart_theme(silhouette_fig, height=380)

        eval_left, eval_right = st.columns(2, gap="large")
        with eval_left:
            st.plotly_chart(inertia_fig, width="stretch")
        with eval_right:
            st.plotly_chart(silhouette_fig, width="stretch")
        with st.expander("Open k=2 to k=10 evaluation table"):
            st.dataframe(k_comparison.round(4), width="stretch", hide_index=True)
    else:
        st.info("Run Codes/evaluate_vertical_farming_kmeans.py to generate the full k=2 to k=10 evaluation.")

    section_header(
        "08B / Cluster evidence",
        "Clustering Model Comparison + Final Selected Model",
        "Four clustering methods are compared before the evidence continues into pairwise sensor views, condition distributions, and centroid averages.",
    )
    st.markdown(
        '<div class="selected-cluster-card"><span>Selected Final Model</span><strong>K-Means</strong>Silhouette 0.190 | Adjusted Rand index 0.724 | Mapped agreement 88.1% | 7 / 7 modes matched</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="workflow-note"><strong>Selection rationale.</strong> K-Means was selected because it gave the strongest overall alignment with the seven actionable growing conditions and is easy to connect to control rules. Some clusters are close because plant stress conditions can naturally overlap, but the modes are kept separate when they trigger different actions.</div>
        """,
        unsafe_allow_html=True,
    )

    comparison_table = get_report_table(str(FARMING_COMPARISON_PATH))
    if not comparison_table.empty:
        display_columns = [
            column for column in [
                "method",
                "silhouette_score",
                "adjusted_rand_index",
                "mapped_agreement",
                "matched_condition_modes",
                "interpretability",
            ]
            if column in comparison_table.columns
        ]
        st.markdown("#### Clustering model comparison")
        comparison_display = comparison_table[display_columns].copy().rename(
            columns={
                "method": "Method",
                "silhouette_score": "Silhouette",
                "adjusted_rand_index": "Adjusted Rand Index",
                "mapped_agreement": "Mapped Agreement",
                "matched_condition_modes": "Matched Modes",
                "interpretability": "Interpretability",
            }
        )
        comparison_display.insert(
            1,
            "Status",
            comparison_display["Method"].map(lambda name: "Selected Final Model" if name == "K-Means" else "Compared"),
        )
        st.dataframe(comparison_display.round(3), width="stretch", hide_index=True)

        cluster_chart_data = comparison_table[["method", "mapped_agreement", "adjusted_rand_index"]].melt(
            id_vars="method",
            var_name="metric",
            value_name="score",
        ).dropna(subset=["score"])
        cluster_chart_data["metric"] = cluster_chart_data["metric"].map(
            {"mapped_agreement": "Mapped Agreement", "adjusted_rand_index": "Adjusted Rand Index"}
        )
        cluster_comparison_fig = px.bar(
            cluster_chart_data,
            x="method",
            y="score",
            color="metric",
            barmode="group",
            title="Condition Alignment Across Clustering Methods",
            labels={"method": "Clustering method", "score": "Score", "metric": "Metric"},
            color_discrete_map={"Mapped Agreement": COLORS["green"], "Adjusted Rand Index": COLORS["blue"]},
        )
        cluster_comparison_fig.update_yaxes(range=[0, 1], tickformat=".0%")
        chart_theme(cluster_comparison_fig, height=430)
        st.plotly_chart(cluster_comparison_fig, width="stretch")
        if FARMING_STRICT_SUMMARY_PATH.exists():
            st.caption("Evidence source: reports/farming_clustering_strict_summary.md")
    else:
        st.info("Run Codes/strict_ml_validation.py to generate the clustering model comparison table.")

    if df.empty or "condition_mode" not in df.columns:
        st.warning("Condition-mode data is not available for the cluster evidence charts.")
    else:
        st.markdown("#### Pairwise diagnostic chart")
        available_pairwise = {
            label: spec
            for label, spec in PAIRWISE_CHARTS.items()
            if spec[0] in df.columns and spec[1] in df.columns
        }
        if available_pairwise:
            selected_pairwise = st.selectbox(
                "Pairwise chart",
                list(available_pairwise.keys()),
                key="vf_pairwise_evidence_chart",
            )
            x_column, y_column, x_label, y_label = available_pairwise[selected_pairwise]
            pairwise_fig = px.scatter(
                df,
                x=x_column,
                y=y_column,
                color="condition_mode",
                color_discrete_map=MODE_COLORS,
                title=selected_pairwise,
                labels={
                    x_column: x_label,
                    y_column: y_label,
                    "condition_mode": "Condition mode",
                },
                opacity=.68,
            )
            chart_theme(pairwise_fig, height=430)
            st.plotly_chart(pairwise_fig, width="stretch")
        else:
            st.info("The dataset is missing the columns needed for pairwise diagnostic charts.")

        st.markdown("#### Condition-mode sensor chart")
        available_condition_charts = {
            label: spec
            for label, spec in CONDITION_SENSOR_CHARTS.items()
            if spec[0] in df.columns
        }
        if available_condition_charts:
            selected_condition_chart = st.selectbox(
                "Condition sensor chart",
                list(available_condition_charts.keys()),
                key="vf_condition_evidence_chart",
            )
            value_column, value_label = available_condition_charts[selected_condition_chart]
            condition_fig = px.box(
                df,
                x="condition_mode",
                y=value_column,
                color="condition_mode",
                color_discrete_map=MODE_COLORS,
                title=selected_condition_chart,
                labels={"condition_mode": "Condition mode", value_column: value_label},
                points="outliers",
            )
            condition_fig.update_layout(showlegend=False)
            chart_theme(condition_fig, height=430)
            st.plotly_chart(condition_fig, width="stretch")

        centroid_table = get_report_table(str(FARMING_CENTROIDS_PATH))
        if centroid_table.empty:
            centroid_columns = [
                "temperature", "humidity", "soil_moisture", "light_lux", "radiation",
                "water_level", "ec_salinity", "ph", "co2",
            ]
            if all(column in df.columns for column in centroid_columns):
                centroid_table = df.groupby("condition_mode")[centroid_columns].mean().round(2).reset_index()
                interpretation_map = {
                    "normal_growth": "Normal Growth: balanced readings",
                    "heat_stress": "Heat Stress: high temperature + high radiation",
                    "dry_soil": "Dry Soil: low soil moisture",
                    "low_light": "Low Light: low light_lux",
                    "high_salinity": "High Salinity: high EC/salinity",
                    "high_humidity": "High Humidity: high humidity",
                    "low_water": "Low Water: low water level",
                }
                centroid_table["interpretation"] = centroid_table["condition_mode"].map(interpretation_map)
        if not centroid_table.empty:
            st.markdown("#### Centroid / condition explanation table")
            st.dataframe(centroid_table, width="stretch", hide_index=True)

    st.markdown(
        f"""
        <div class="stat-grid">
            <div class="stat"><span>Dataset rows</span><strong>{len(df):,}</strong></div>
            <div class="stat"><span>Columns</span><strong>{len(df.columns)}</strong></div>
            <div class="stat"><span>Clusters</span><strong>{metrics.get('n_clusters', bundle['kmeans'].n_clusters)}</strong></div>
            <div class="stat"><span>Silhouette</span><strong>{metrics.get('silhouette_score', 0):.3f}</strong></div>
            <div class="stat"><span>Model file</span><strong>.pkl</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    feature_tags = "".join(f'<span class="feature-tag">{feature}</span>' for feature in bundle["features"])
    st.markdown(f'<div class="feature-list"><b>Model features</b><br>{feature_tags}</div>', unsafe_allow_html=True)
    st.markdown("### Dataset preview")
    if df.empty:
        st.warning("Vertical farming dataset not found.")
    else:
        rows_to_show = st.slider("Rows to display", 10, min(100, len(df)), 30, key="vf_rows")
        st.dataframe(df.head(rows_to_show), width="stretch", hide_index=True)

        if "condition_mode" in df.columns:
            counts = df["condition_mode"].value_counts().reset_index()
            counts.columns = ["condition_mode", "count"]
            count_fig = px.bar(
                counts,
                x="condition_mode",
                y="count",
                color="condition_mode",
                color_discrete_map=MODE_COLORS,
                title="Cluster Mode Counts",
                labels={"condition_mode": "Condition mode", "count": "Rows"},
                text_auto=True,
            )
            count_fig.update_layout(showlegend=False)
            chart_theme(count_fig)
            st.plotly_chart(count_fig, width="stretch")

    st.markdown(
        """
        <div class="workflow-note"><b>Bundle contract:</b> model_type, features, raw_features, engineered_features, scaler, kmeans, cluster_mode_map, surrogate_tree, action_rules, and metrics remain unchanged.</div>
        """,
        unsafe_allow_html=True,
    )


with tab_evidence:
    st.markdown("### Environmental analytics")
    if df.empty:
        st.warning("Dataset not found, so analytics cannot be displayed.")
    else:
        color_column = "condition_mode" if "condition_mode" in df.columns else None
        left_chart, right_chart = st.columns(2, gap="large")

        temp_soil = px.scatter(
            df,
            x="temperature",
            y="soil_moisture",
            color=color_column,
            color_discrete_map=MODE_COLORS,
            title="Temperature vs Soil Moisture",
            labels={"temperature": "Temperature (C)", "soil_moisture": "Soil moisture (%)", "condition_mode": "Mode"},
            opacity=.65,
        )
        chart_theme(temp_soil)
        with left_chart:
            st.plotly_chart(temp_soil, width="stretch")
            st.markdown('<div class="chart-caption">Heat and root-zone dryness can appear together, helping explain irrigation and cooling demand.</div>', unsafe_allow_html=True)

        light_rad = px.scatter(
            df,
            x="light_lux",
            y="radiation",
            color=color_column,
            color_discrete_map=MODE_COLORS,
            title="Light Level vs Radiation",
            labels={"light_lux": "Light level (lux)", "radiation": "Radiation (W/m2)", "condition_mode": "Mode"},
            opacity=.65,
        )
        chart_theme(light_rad)
        with right_chart:
            st.plotly_chart(light_rad, width="stretch")
            st.markdown('<div class="chart-caption">This view distinguishes low-light demand from high-radiation heat pressure.</div>', unsafe_allow_html=True)

        if "condition_mode" in df.columns:
            averages = df.groupby("condition_mode")[["temperature", "humidity", "soil_moisture", "water_level", "ec_salinity"]].mean().reset_index()
            averages_long = averages.melt(id_vars="condition_mode", var_name="sensor", value_name="average")
            average_fig = px.bar(
                averages_long,
                x="condition_mode",
                y="average",
                color="sensor",
                barmode="group",
                title="Average Sensor Values per Condition Mode",
                labels={"condition_mode": "Condition mode", "average": "Average value", "sensor": "Sensor"},
            )
            chart_theme(average_fig, height=500)
            st.plotly_chart(average_fig, width="stretch")
            st.markdown('<div class="chart-caption">Mode averages show the environmental signature behind each readable condition label.</div>', unsafe_allow_html=True)

        numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
        correlation = df[numeric_columns].corr().round(2)
        corr_fig = px.imshow(
            correlation,
            title="Sensor Correlation Matrix",
            color_continuous_scale=["#dceeff", "#fffdf8", "#4ca879"],
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        chart_theme(corr_fig, height=720)
        st.plotly_chart(corr_fig, width="stretch")
        st.markdown('<div class="chart-caption">The matrix shows which numeric sensor and risk features move together across the dataset.</div>', unsafe_allow_html=True)


with tab_connection:
    section_header(
        "07 / Node-RED control flow",
        "How sensor values travel through the IoT system",
        "Node-RED formats readings, calls the Flask API, displays the result, and routes actions toward devices.",
    )
    node_red_steps = [
        ("nr-inject", "Sensor simulation / ESP32", "Injects live or simulated readings"),
        ("nr-function", "Function: format payload", "Builds the API JSON request"),
        ("nr-http", "HTTP request", "POST to the Flask endpoint"),
        ("nr-ml", ".pkl model prediction", "Scaler + K-Means + action rules"),
        ("nr-function", "Function: parse actions", "Reads mode and actuator outputs"),
        ("nr-dashboard", "Dashboard widgets", "Shows sensors, mode, and alerts"),
        ("nr-output", "Actuators / phone alert", "Fan, pumps, LEDs, mist, notification"),
    ]
    node_red_html = ""
    for index, (node_class, title, text) in enumerate(node_red_steps):
        node_red_html += f'<div class="nr-node {node_class}"><strong>{title}</strong><span>{text}</span></div>'
        if index < len(node_red_steps) - 1:
            node_red_html += '<div class="nr-wire">&#8594;</div>'
    st.markdown(f'<div class="node-red-flow">{node_red_html}</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="node-red-note"><strong>Node-RED does not train the model.</strong> It sends sensor values to the Flask API. The API loads the saved <code>.pkl</code> model and returns the predicted condition mode and actions. Node-RED then displays or routes those actions to devices.</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### API files and endpoint")
    connection_col_1, connection_col_2 = st.columns(2)
    with connection_col_1:
        st.code("api/farming_api.py\napi/vertical_farming_predictor.py\nmodels/vertical_farming_model_bundle.pkl", language="text")
    with connection_col_2:
        st.code("POST http://127.0.0.1:5000/predict_vertical_farming", language="text")
    with st.expander("Example API payload"):
        st.code(
            """{
  "temperature": 37,
  "humidity": 42,
  "light_lux": 12000,
  "radiation": 820,
  "soil_moisture": 24,
  "water_level": 65,
  "ec_salinity": 1.7,
  "ph": 6.2,
  "co2": 720,
  "rack_level": 2,
  "tray_position": 3,
  "plant_density": 0.75,
  "month": 7,
  "hour": 14
}""",
            language="json",
        )


# -----------------------------------------------------------------------------
# 09 Final impact
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="impact-panel">
        <div class="section-number">09 / Final impact</div>
        <h2>Sensor readings become intelligent environmental control.</h2>
        <p>This vertical farming system belongs to the Adaptive Agricultural Research Center in El Minya. It combines architecture, smart agriculture, IoT, and AI to create repeatable indoor growing conditions for research in a hot-dry climate.</p>
        <div class="impact-cards">
            <div class="impact-card"><strong>Stable Plant Growth</strong><span>Responds to heat, moisture, light, humidity, salinity, and water risk.</span></div>
            <div class="impact-card"><strong>Climate Resilience</strong><span>Maintains controlled indoor conditions despite El Minya's external heat.</span></div>
            <div class="impact-card"><strong>Smart Resource Use</strong><span>Coordinates water, LEDs, ventilation, misting, and nutrients only as needed.</span></div>
            <div class="impact-card"><strong>Research Reliability</strong><span>Creates measurable and repeatable conditions for crop experiments.</span></div>
            <div class="impact-card"><strong>Architecture + Agriculture + AI</strong><span>Connects the physical rack to Streamlit, Flask, Node-RED, ESP32, and the saved model.</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
