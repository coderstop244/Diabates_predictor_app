import pandas as pd
import numpy as np
import streamlit as st
import joblib
import math

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GlycoScan – Diabetes Risk Analyzer",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_my_model():
    """Load the trained diabetes prediction model once per session."""
    model_path = "Dibatese_prediction_model.joblib"
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        st.error(f"Model file '{model_path}' not found.")
        return None


# ── SVG Gauge Builder ────────────────────────────────────────────────────────
def build_gauge_svg(risk_pct: float) -> str:
    """Return an SVG semi-circular gauge with a needle at *risk_pct* (0-100)."""
    # Arc parameters
    cx, cy, r = 150, 140, 110
    # Needle angle (180 = 0%, 0 = 100%)
    needle_angle = 180 - (risk_pct / 100) * 180
    needle_rad = math.radians(needle_angle)

    # Determine color & label
    if risk_pct < 30:
        label, sub_label, accent = "Low Risk", "HEALTHY", "#2ecc71"
    elif risk_pct < 55:
        label, sub_label, accent = "Moderate Risk", "WATCH", "#f1c40f"
    elif risk_pct < 75:
        label, sub_label, accent = "Elevated Risk", "ELEVATED RISK", "#e67e22"
    else:
        label, sub_label, accent = "High Risk", "HIGH RISK", "#e74c3c"

    # Needle triangle points (tapered shape like a real speedometer)
    needle_len = r - 15
    needle_half_w = 5  # half-width at base
    # Tip of the needle
    tip_x = cx + needle_len * math.cos(needle_rad)
    tip_y = cy - needle_len * math.sin(needle_rad)
    # Base left & right (perpendicular to needle direction)
    perp_rad = needle_rad + math.pi / 2
    base_lx = cx + needle_half_w * math.cos(perp_rad)
    base_ly = cy - needle_half_w * math.sin(perp_rad)
    base_rx = cx - needle_half_w * math.cos(perp_rad)
    base_ry = cy + needle_half_w * math.sin(perp_rad)
    # Tail (short extension behind center)
    tail_len = 18
    tail_x = cx - tail_len * math.cos(needle_rad)
    tail_y = cy + tail_len * math.sin(needle_rad)

    svg = f"""
    <svg viewBox="0 0 300 195" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:340px;margin:auto;display:block;">
      <defs>
        <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#2ecc71"/>
          <stop offset="25%" stop-color="#a8e063"/>
          <stop offset="45%" stop-color="#f1c40f"/>
          <stop offset="65%" stop-color="#e67e22"/>
          <stop offset="85%" stop-color="#e74c3c"/>
          <stop offset="100%" stop-color="#c0392b"/>
        </linearGradient>
        <linearGradient id="needleGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#f0f0f0"/>
          <stop offset="40%" stop-color="#e0e0e0"/>
          <stop offset="70%" stop-color="#c0c0c0"/>
          <stop offset="100%" stop-color="#a0a0a0"/>
        </linearGradient>
        <radialGradient id="hubGrad" cx="50%" cy="40%" r="50%">
          <stop offset="0%" stop-color="#555"/>
          <stop offset="60%" stop-color="#333"/>
          <stop offset="100%" stop-color="#111"/>
        </radialGradient>
        <filter id="glow">
          <feGaussianBlur stdDeviation="3" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
        <filter id="needleShadow">
          <feDropShadow dx="1" dy="2" stdDeviation="3" flood-color="#00000080"/>
        </filter>
        <filter id="tipGlow">
          <feGaussianBlur stdDeviation="4" result="blur"/>
          <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        </filter>
      </defs>
      <!-- background arc -->
      <path d="M 30,145 A 110,110 0 0,1 270,145" fill="none" stroke="#1a2a3a" stroke-width="24" stroke-linecap="round"/>
      <!-- colored arc -->
      <path d="M 30,145 A 110,110 0 0,1 270,145" fill="none" stroke="url(#arcGrad)" stroke-width="20" stroke-linecap="round" filter="url(#glow)"/>
      <!-- outer tick marks -->
      {"".join(f'<line x1="{cx + (r+8)*math.cos(math.radians(180 - i*18))}" y1="{cy+5 - (r+8)*math.sin(math.radians(180 - i*18))}" x2="{cx + (r+18)*math.cos(math.radians(180 - i*18))}" y2="{cy+5 - (r+18)*math.sin(math.radians(180 - i*18))}" stroke="#ffffff40" stroke-width="2" stroke-linecap="round"/>' for i in range(11))}
      <!-- minor tick marks -->
      {"".join(f'<line x1="{cx + (r+8)*math.cos(math.radians(180 - i*9))}" y1="{cy+5 - (r+8)*math.sin(math.radians(180 - i*9))}" x2="{cx + (r+13)*math.cos(math.radians(180 - i*9))}" y2="{cy+5 - (r+13)*math.sin(math.radians(180 - i*9))}" stroke="#ffffff20" stroke-width="1"/>' for i in range(21) if i % 2 != 0)}
      <!-- needle shadow -->
      <polygon points="{tip_x},{tip_y+5} {base_lx+1},{base_ly+5+3} {tail_x+1},{tail_y+5+3} {base_rx+1},{base_ry+5+3}"
               fill="#00000040" filter="url(#needleShadow)"/>
      <!-- needle body (triangular taper) -->
      <polygon points="{tip_x},{tip_y+5} {base_lx},{base_ly+5} {tail_x},{tail_y+5} {base_rx},{base_ry+5}"
               fill="url(#needleGrad)" stroke="#ffffff60" stroke-width="0.5"/>
      <!-- needle center line (highlight) -->
      <line x1="{cx}" y1="{cy+5}" x2="{tip_x}" y2="{tip_y+5}"
            stroke="#ffffff50" stroke-width="1"/>
      <!-- glowing tip dot -->
      <circle cx="{tip_x}" cy="{tip_y+5}" r="3" fill="{accent}" filter="url(#tipGlow)"/>
      <!-- center hub (3D layered) -->
      <circle cx="{cx}" cy="{cy+5}" r="14" fill="#1a1a2e" stroke="#333" stroke-width="1"/>
      <circle cx="{cx}" cy="{cy+5}" r="11" fill="url(#hubGrad)" stroke="#555" stroke-width="0.5"/>
      <circle cx="{cx}" cy="{cy+5}" r="5" fill="#222" stroke="#666" stroke-width="0.5"/>
      <circle cx="{cx-1}" cy="{cy+3}" r="2" fill="#ffffff15"/>
      <!-- labels -->
      <text x="{cx}" y="{cy - 32}" text-anchor="middle" fill="white" font-size="14" font-family="Inter,sans-serif" font-weight="600">{label} ({int(risk_pct)}%)</text>
      <text x="{cx}" y="{cy - 14}" text-anchor="middle" fill="{accent}" font-size="11" font-family="Inter,sans-serif" font-weight="700" letter-spacing="2">{sub_label}</text>
      <text x="25" y="165" fill="#ffffff90" font-size="9" font-family="Inter,sans-serif">Low Risk</text>
      <text x="230" y="165" fill="#ffffff90" font-size="9" font-family="Inter,sans-serif">High Risk</text>
    </svg>"""
    return svg


# ── Metric Card HTML ─────────────────────────────────────────────────────────
def metric_card(icon, title, value, unit, status, status_color, bar_colors):
    bars_html = "".join(
        f'<div style="width:6px;height:{h}px;background:{c};border-radius:2px;"></div>'
        for h, c in bar_colors
    )
    return f"""
    <div style="background:linear-gradient(145deg,#0f2027,#162d3d);border-radius:14px;padding:14px 10px;
                flex:1;min-width:0;text-align:center;border:1px solid #ffffff12;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <span style="font-size:10px;color:#ffffffb0;font-weight:600;">{title}</span>
        <span style="font-size:12px;">{icon}</span>
      </div>
      <div style="font-size:22px;font-weight:700;color:white;margin:2px 0;">{value}</div>
      <div style="font-size:9px;color:#ffffff70;margin-bottom:6px;">{unit}</div>
      <div style="display:flex;gap:3px;justify-content:center;align-items:flex-end;height:22px;margin-bottom:6px;">
        {bars_html}
      </div>
      <div style="display:inline-block;background:{status_color}22;color:{status_color};
                  font-size:9px;font-weight:600;padding:2px 8px;border-radius:10px;">
        ● {status}
      </div>
    </div>"""


# ── Risk Factor Card ─────────────────────────────────────────────────────────
def risk_factor_card(title, status, status_color):
    return f"""
    <div style="background:#0d1b2a;border-radius:12px;padding:12px 14px;flex:1;min-width:0;
                border:1px solid #ffffff10;">
      <div style="font-size:11px;font-weight:600;color:#ffffffd0;margin-bottom:4px;">{title}</div>
      <div style="font-size:10px;color:{status_color};font-weight:600;">{status}</div>
    </div>"""


# ── CSS ──────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    /* ── Hide Streamlit chrome ── */
    #MainMenu, header, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {visibility:hidden;height:0;}
    .block-container {padding-top:1rem !important;padding-bottom:0 !important;}

    /* ── Global ── */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background: #080e17 !important;
        font-family: 'Inter', sans-serif !important;
    }
    [data-testid="stMainBlockContainer"] {max-width:420px !important; margin:auto;}

    /* ── Phone Frame ── */
    .phone-frame {
        background: linear-gradient(165deg, #0b1e2d 0%, #0a1628 40%, #091220 100%);
        border-radius: 40px;
        padding: 18px 14px 0 14px;
        max-width: 400px;
        margin: 10px auto;
        box-shadow: 0 0 60px #00000080, 0 0 120px #0e4a6030, inset 0 1px 0 #ffffff10;
        border: 2px solid #ffffff0d;
        position: relative;
        overflow: hidden;
    }
    .phone-frame::before {
        content: '';
        position: absolute;
        top: 0; left: 50%; transform: translateX(-50%);
        width: 120px; height: 28px;
        background: #000;
        border-radius: 0 0 18px 18px;
        z-index: 10;
    }

    /* ── Header ── */
    .header {
        display: flex; justify-content: space-between; align-items: center;
        padding: 32px 6px 8px 6px;
    }
    .logo {
        font-size: 18px; font-weight: 800; color: white;
        letter-spacing: 2px;
        background: linear-gradient(90deg,#2ecc71,#27ae60);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }

    /* ── Info Banner ── */
    .info-banner {
        background: linear-gradient(135deg,#0e2a3a,#122940);
        border-radius: 14px; padding: 12px 14px; margin: 10px 0;
        border: 1px solid #ffffff0a; text-align: center;
    }
    .info-banner p {font-size:11px;color:#ffffffb0;margin:0;line-height:1.5;}
    .info-banner .dates {font-size:9px;color:#ffffff50;margin-top:6px;}

    /* ── Metrics Row ── */
    .metrics-row {
        display: flex; gap: 8px; margin: 10px 0;
    }

    /* ── Section Title ── */
    .section-title {
        font-size: 14px; font-weight: 700; color: #ffffffd0;
        margin: 16px 0 8px 4px;
    }

    /* ── Risk Factors Row ── */
    .risk-row {display:flex;gap:8px;margin-bottom:12px;}

    /* ── Action Buttons ── */
    .action-row {display:flex;gap:8px;margin:12px 0 16px 0;}
    .action-btn {
        flex:1; border-radius:14px; padding:14px 8px; text-align:center;
        font-size:12px; font-weight:700; color:white; cursor:pointer;
        border:none; transition: transform .15s, box-shadow .15s;
    }
    .action-btn:hover {transform:translateY(-2px);box-shadow:0 6px 20px #00000060;}
    .btn-teal {background:linear-gradient(135deg,#0d7377,#14a085);}
    .btn-blue {background:linear-gradient(135deg,#1a5276,#2471a3);}
    .btn-green {background:linear-gradient(135deg,#1e8449,#27ae60);}

    /* ── Bottom Nav ── */
    .bottom-nav {
        display:flex; justify-content:space-around; align-items:center;
        padding:12px 0 18px 0; border-top:1px solid #ffffff10;
        margin-top: 8px;
    }
    .nav-item {text-align:center;cursor:pointer;flex:1;}
    .nav-item .nav-icon {font-size:18px;display:block;}
    .nav-item .nav-label {font-size:9px;color:#ffffff50;margin-top:2px;display:block;}
    .nav-item.active .nav-icon {color:#2ecc71;}
    .nav-item.active .nav-label {color:#2ecc71;font-weight:600;}

    /* ── Streamlit overrides ── */
    .stSelectbox label, .stNumberInput label {
        color:#ffffffb0 !important; font-size:12px !important; font-weight:500 !important;
    }
    .stSelectbox > div > div, .stNumberInput > div > div > input {
        background:#0d1b2a !important; color:white !important;
        border:1px solid #ffffff15 !important; border-radius:10px !important;
        font-size:13px !important;
    }
    div[data-testid="stForm"] {
        background: linear-gradient(160deg,#0e1f30,#0b1926) !important;
        border: 1px solid #ffffff0d !important; border-radius: 18px !important;
        padding: 18px !important;
    }
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(135deg,#2ecc71,#27ae60) !important;
        color: white !important; border: none !important;
        border-radius: 12px !important; font-weight: 700 !important;
        font-size: 14px !important; padding: 10px !important;
        width: 100% !important; transition: transform .15s !important;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 24px #2ecc7140 !important;
    }
    div[data-testid="stExpander"] {
        background: transparent !important;
        border: 1px solid #ffffff10 !important;
        border-radius: 16px !important;
    }
    div[data-testid="stExpander"] summary {
        color: #ffffffc0 !important; font-weight: 600 !important;
    }
    div[data-testid="stExpander"] summary span {
        color: #2ecc71 !important;
    }
    .stMarkdown { color: #ffffffb0; }
    </style>
    """, unsafe_allow_html=True)


# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    inject_css()
    model = load_my_model()

    # ── Session state defaults ──
    if "predicted" not in st.session_state:
        st.session_state.predicted = False
    if "risk_pct" not in st.session_state:
        st.session_state.risk_pct = 0.0
    if "prediction" not in st.session_state:
        st.session_state.prediction = None
    if "inputs" not in st.session_state:
        st.session_state.inputs = {}
    if "show_report" not in st.session_state:
        st.session_state.show_report = False
    if "show_plan" not in st.session_state:
        st.session_state.show_plan = False

    # ── Phone Frame Start ──
    st.markdown('<div class="phone-frame">', unsafe_allow_html=True)

    # ── Header ──
    st.markdown("""
    <div class="header" style="justify-content:center;">
        <div style="display:flex;align-items:center;gap:8px;">
            <span style="font-size:22px;">🩺</span>
            <span class="logo">GLYCOSCAN</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Gauge ──
    if st.session_state.predicted:
        risk = st.session_state.risk_pct
        gauge_svg = build_gauge_svg(risk)
        st.markdown(gauge_svg, unsafe_allow_html=True)

        # Risk description
        if risk < 30:
            desc = "Based on your data, your risk of developing Type 2 Diabetes is <b style='color:#2ecc71;'>low</b>. Keep up the great work!"
        elif risk < 55:
            desc = "Based on your data, your risk of developing Type 2 Diabetes is <b style='color:#f1c40f;'>moderate</b>. Let's take proactive steps!"
        elif risk < 75:
            desc = "Based on your data, your risk of developing Type 2 Diabetes is <b style='color:#e67e22;'>elevated</b>. Action is recommended."
        else:
            desc = "Based on your data, your risk of developing Type 2 Diabetes is <b style='color:#e74c3c;'>high</b>. Please consult a healthcare professional."

        from datetime import datetime, timedelta
        today = datetime.now().strftime("%m/%d/%y")
        next_check = (datetime.now() + timedelta(days=30)).strftime("%m/%d/%y")

        st.markdown(f"""
        <div class="info-banner">
            <p>{desc}</p>
            <p class="dates">Last Scan: {today} | Next Check: {next_check}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Default empty gauge
        gauge_svg = build_gauge_svg(0)
        st.markdown(gauge_svg, unsafe_allow_html=True)
        st.markdown("""
        <div class="info-banner">
            <p>Enter your health data below and tap <b style="color:#2ecc71;">Analyze Risk</b> to get your personalized diabetes risk assessment.</p>
        </div>
        """, unsafe_allow_html=True)

    # ── Input Form ──
    with st.expander("📋 Enter Health Data", expanded=not st.session_state.predicted):
        with st.form("health_form"):
            col_a, col_b = st.columns(2)
            with col_a:
                p1 = st.number_input("Age", min_value=18, max_value=80, value=30, step=1)
                p2 = st.number_input("BMI", min_value=17.0, max_value=42.0, value=24.0, step=0.1)
                p3 = st.number_input("Glucose (mg/dL)", min_value=70, max_value=220, value=100, step=1)
                p6 = st.number_input("Insulin (µU/mL)", min_value=15, max_value=300, value=80, step=1)
            with col_b:
                p4 = st.number_input("Blood Pressure", min_value=90, max_value=180, value=120, step=1)
                p5 = st.number_input("Cholesterol", min_value=120, max_value=320, value=200, step=1)
                p7 = st.number_input("HbA1c (%)", min_value=4.5, max_value=11.5, value=5.4, step=0.1)
                s1 = st.selectbox("Gender", ("Male", "Female"))

            col_c, col_d = st.columns(2)
            with col_c:
                s2 = st.selectbox("Smoking Status", ("Never", "Former", "Current"))
                s3 = st.selectbox("Physical Activity", ("High", "Moderate", "Low"))
            with col_d:
                s4 = st.selectbox("Family History", ("No", "Yes"))

            submitted = st.form_submit_button("🔬  Analyze Risk")

        if submitted and model is not None:
            # Encode categorical inputs
            gender_enc = 0 if s1 == "Male" else 1
            smoking_enc = {"Current": 0, "Never": 1, "Former": 2}[s2]
            activity_enc = {"High": 0, "Low": 1, "Moderate": 2}[s3]
            family_enc = 0 if s4 == "Yes" else 1

            data_new = pd.DataFrame({
                "Age": p1, "Gender": gender_enc, "BMI": p2,
                "Glucose": p3, "Blood_Pressure": p4, "Cholesterol": p5,
                "Insulin": p6, "HbA1c": p7,
                "Smoking_Status": smoking_enc,
                "Physical_Activity": activity_enc,
                "Family_History": family_enc,
            }, index=[0])

            pred = model.predict(data_new)

            # Try predict_proba; fall back to deterministic
            try:
                proba = model.predict_proba(data_new)
                # Class 0 = high risk in original code
                risk_pct = float(proba[0][0]) * 100
            except AttributeError:
                risk_pct = 82.0 if pred[0] == 0 else 18.0

            st.session_state.predicted = True
            st.session_state.prediction = int(pred[0])
            st.session_state.risk_pct = round(risk_pct, 1)
            st.session_state.inputs = {
                "age": p1, "bmi": p2, "glucose": p3,
                "bp": p4, "cholesterol": p5, "insulin": p6,
                "hba1c": p7, "gender": s1, "smoking": s2,
                "activity": s3, "family": s4,
            }
            st.session_state.show_report = False
            st.session_state.show_plan = False
            st.rerun()

    # ── Post-Prediction Dashboard ──
    if st.session_state.predicted:
        inp = st.session_state.inputs
        risk = st.session_state.risk_pct

        # ── Health Metric Cards ──
        # Glucose status
        g = inp["glucose"]
        if g < 100:
            g_status, g_color = "Normal", "#2ecc71"
        elif g < 126:
            g_status, g_color = "Prediabetic", "#e67e22"
        else:
            g_status, g_color = "Diabetic", "#e74c3c"

        # BMI status
        b = inp["bmi"]
        if b < 18.5:
            b_status, b_color = "Underweight", "#3498db"
        elif b < 25:
            b_status, b_color = "Normal", "#2ecc71"
        elif b < 30:
            b_status, b_color = "Overweight", "#e67e22"
        else:
            b_status, b_color = "Obese", "#e74c3c"

        # HbA1c status
        h = inp["hba1c"]
        if h < 5.7:
            h_status, h_color = "Normal", "#2ecc71"
        elif h < 6.5:
            h_status, h_color = "Prediabetic", "#e67e22"
        else:
            h_status, h_color = "Diabetic", "#e74c3c"

        # Activity status
        a = inp["activity"]
        if a == "High":
            a_status, a_color, a_val = "Active", "#2ecc71", "High"
        elif a == "Moderate":
            a_status, a_color, a_val = "Moderate", "#f1c40f", "Med"
        else:
            a_status, a_color, a_val = "Low", "#e74c3c", "Low"

        cards = "".join([
            metric_card("🩸", "Blood<br>Glucose", int(g), "mg/dL", g_status, g_color,
                        [(8, "#2ecc71"), (14, "#2ecc71"), (10, "#f1c40f"), (16, g_color)]),
            metric_card("⚖️", "BMI", f"{b:.1f}", "", b_status, b_color,
                        [(12, "#3498db"), (10, "#2ecc71"), (15, b_color), (8, "#f1c40f")]),
            metric_card("🔥", "HbA1c", f"{h:.1f}%", "", h_status, h_color,
                        [(6, "#e74c3c"), (12, "#e67e22"), (9, h_color), (15, "#f1c40f")]),
            metric_card("🏃", "Physical<br>Activity", a_val, "", a_status, a_color,
                        [(10, a_color), (7, "#3498db"), (13, "#2ecc71"), (9, "#f1c40f")]),
        ])
        st.markdown(f'<div class="metrics-row">{cards}</div>', unsafe_allow_html=True)

        # ── Key Risk Factors ──
        st.markdown('<div class="section-title">Key Risk Factors</div>', unsafe_allow_html=True)

        # Smoking
        sm = inp["smoking"]
        if sm == "Current":
            sm_status, sm_color = "Quit recommended", "#e74c3c"
        elif sm == "Former":
            sm_status, sm_color = "Monitor closely", "#e67e22"
        else:
            sm_status, sm_color = "Good, Non-smoker", "#2ecc71"

        # Activity risk
        if a == "Low":
            act_status, act_color = "Increase suggested", "#e67e22"
        elif a == "Moderate":
            act_status, act_color = "Good, keep it up", "#f1c40f"
        else:
            act_status, act_color = "Excellent", "#2ecc71"

        # Family History
        fam = inp["family"]
        if fam == "Yes":
            fam_status, fam_color = "Genetic risk present", "#e67e22"
        else:
            fam_status, fam_color = "No family history", "#2ecc71"

        rf = "".join([
            risk_factor_card("Smoking Status", sm_status, sm_color),
            risk_factor_card("Physical Activity", act_status, act_color),
            risk_factor_card("Family History", fam_status, fam_color),
        ])
        st.markdown(f'<div class="risk-row">{rf}</div>', unsafe_allow_html=True)

        # ── Action Buttons ──
        st.markdown("""
        <div class="action-row">
            <div class="action-btn btn-teal" id="btn-log">📋<br><span style="font-size:11px;">Log Health<br>Data</span></div>
            <div class="action-btn btn-blue" id="btn-report">📊<br><span style="font-size:11px;">View Full<br>Report</span></div>
            <div class="action-btn btn-green" id="btn-plan">🎯<br><span style="font-size:11px;">Start Risk<br>Plan</span></div>
        </div>
        """, unsafe_allow_html=True)

        # Streamlit interactive buttons (functional)
        bcol1, bcol2, bcol3 = st.columns(3)
        with bcol1:
            if st.button("🔄 New Scan", use_container_width=True):
                st.session_state.predicted = False
                st.session_state.show_report = False
                st.session_state.show_plan = False
                st.rerun()
        with bcol2:
            if st.button("📊 Full Report", use_container_width=True):
                st.session_state.show_report = not st.session_state.show_report
                st.session_state.show_plan = False
                st.rerun()
        with bcol3:
            if st.button("🎯 Risk Plan", use_container_width=True):
                st.session_state.show_plan = not st.session_state.show_plan
                st.session_state.show_report = False
                st.rerun()

        # ── Full Report Panel ──
        if st.session_state.show_report:
            st.markdown("""<div style="background:linear-gradient(145deg,#0e2235,#0b1926);border-radius:16px;
                        padding:16px;margin:8px 0;border:1px solid #ffffff0d;">
                <div style="font-size:14px;font-weight:700;color:white;margin-bottom:10px;">📊 Detailed Health Report</div>
            """, unsafe_allow_html=True)

            report_data = {
                "Parameter": ["Age", "Gender", "BMI", "Glucose", "Blood Pressure",
                              "Cholesterol", "Insulin", "HbA1c", "Smoking", "Activity", "Family History"],
                "Value": [inp["age"], inp["gender"], inp["bmi"], inp["glucose"], inp["bp"],
                          inp["cholesterol"], inp["insulin"], inp["hba1c"],
                          inp["smoking"], inp["activity"], inp["family"]],
                "Status": [
                    "✅" if inp["age"] < 45 else "⚠️",
                    "—",
                    "✅" if 18.5 <= inp["bmi"] < 25 else "⚠️",
                    "✅" if inp["glucose"] < 100 else ("⚠️" if inp["glucose"] < 126 else "🔴"),
                    "✅" if inp["bp"] < 130 else "⚠️",
                    "✅" if inp["cholesterol"] < 200 else "⚠️",
                    "✅" if inp["insulin"] < 170 else "⚠️",
                    "✅" if inp["hba1c"] < 5.7 else ("⚠️" if inp["hba1c"] < 6.5 else "🔴"),
                    "✅" if inp["smoking"] == "Never" else "⚠️",
                    "✅" if inp["activity"] == "High" else ("⚠️" if inp["activity"] == "Moderate" else "🔴"),
                    "✅" if inp["family"] == "No" else "⚠️",
                ]
            }
            st.dataframe(pd.DataFrame(report_data), use_container_width=True, hide_index=True)
            st.markdown(f"""
                <div style="text-align:center;margin-top:8px;">
                    <span style="font-size:20px;font-weight:800;color:{'#e74c3c' if risk > 55 else '#2ecc71'};">
                        Overall Risk: {risk:.1f}%
                    </span>
                </div>
            </div>""", unsafe_allow_html=True)

        # ── Risk Plan Panel ──
        if st.session_state.show_plan:
            recommendations = []
            if inp["bmi"] >= 25:
                recommendations.append("🏋️ **Weight Management**: Aim to reduce BMI below 25 through balanced diet and exercise.")
            if inp["glucose"] >= 100:
                recommendations.append("🍎 **Blood Sugar Control**: Reduce refined carbs, increase fiber intake, monitor glucose regularly.")
            if inp["hba1c"] >= 5.7:
                recommendations.append("🩸 **HbA1c Reduction**: Work with your doctor on a plan to lower HbA1c below 5.7%.")
            if inp["activity"] in ("Low", "Moderate"):
                recommendations.append("🏃 **Increase Activity**: Aim for 150+ minutes of moderate exercise per week.")
            if inp["smoking"] in ("Current", "Former"):
                recommendations.append("🚭 **Quit Smoking**: Smoking increases insulin resistance and diabetes risk.")
            if inp["family"] == "Yes":
                recommendations.append("👨‍👩‍👧 **Genetic Risk**: Regular screenings are essential with family history of diabetes.")
            if inp["bp"] >= 130:
                recommendations.append("💊 **Blood Pressure**: Work on reducing BP through low-sodium diet and regular exercise.")
            if inp["cholesterol"] >= 200:
                recommendations.append("🥗 **Cholesterol**: Reduce saturated fats, increase omega-3 intake.")

            if not recommendations:
                recommendations.append("🎉 **Great job!** Your health metrics look good. Maintain your current lifestyle!")

            st.markdown("""<div style="background:linear-gradient(145deg,#0e2235,#0b1926);border-radius:16px;
                        padding:16px;margin:8px 0;border:1px solid #ffffff0d;">
                <div style="font-size:14px;font-weight:700;color:white;margin-bottom:10px;">🎯 Personalized Risk Reduction Plan</div>
            """, unsafe_allow_html=True)
            for rec in recommendations:
                st.markdown(rec)
            st.markdown("</div>", unsafe_allow_html=True)

    # ── Bottom Navigation ──
    st.markdown("""
    <div class="bottom-nav">
        <div class="nav-item active">
            <span class="nav-icon">🏠</span>
            <span class="nav-label">Home</span>
        </div>
        <div class="nav-item">
            <span class="nav-icon">📈</span>
            <span class="nav-label">Trends</span>
        </div>
        <div class="nav-item">
            <span class="nav-icon">🏃</span>
            <span class="nav-label">Activities</span>
        </div>
        <div class="nav-item">
            <span class="nav-icon">👤</span>
            <span class="nav-label">Profile</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Close Phone Frame ──
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Footer ──
    st.markdown("""
    <div style="text-align:center;padding:16px;margin-top:8px;">
        <span style="font-size:10px;color:#ffffff30;">
            GlycoScan · Diabetes Risk Analyzer · Powered by Decision Tree ML Model
        </span>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
