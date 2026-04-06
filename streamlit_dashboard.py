import pandas as pd
import streamlit as st
import plotly.express as px

from preprocessing import preprocess_data
from anomaly_detection import detect_faults
from rul_prediction import predict_rul
from reinforcement_learning import maintenance_decision
from quantum_optimizer import run_quantum_model


st.set_page_config(
    page_title="Aerospace AI Predictive Maintenance",
    page_icon="✈️",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600&family=Space+Grotesk:wght@400;500;600&display=swap');

    :root {
        --ink: #0c1224;
        --muted: #5c667f;
        --bg: #f5f1ea;
        --card: #ffffff;
        --accent: #0a6b5f;
        --accent-2: #e26d3d;
        --accent-3: #d1a33c;
        --line: #e5dfd5;
        --shadow: 0 18px 55px rgba(8, 13, 26, 0.14);
    }

    .stApp {
        background:
            radial-gradient(900px 500px at 8% 0%, rgba(226, 109, 61, 0.10), transparent 60%),
            radial-gradient(1000px 550px at 92% 4%, rgba(10, 107, 95, 0.12), transparent 60%),
            linear-gradient(180deg, rgba(245, 241, 234, 1) 0%, rgba(250, 248, 244, 1) 100%);
        color: var(--ink);
        font-family: 'Space Grotesk', sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 4rem;
        max-width: 1280px;
    }

    .hero {
        background: linear-gradient(130deg, #0b1424 0%, #0c2b2a 50%, #0a1628 100%);
        color: #f7f3ea;
        border-radius: 20px;
        padding: 2rem 2.4rem;
        box-shadow: var(--shadow);
        border: 1px solid rgba(255, 255, 255, 0.1);
        position: relative;
        overflow: hidden;
    }

    .hero::after {
        content: "";
        position: absolute;
        inset: 0;
        background:
            linear-gradient(90deg, rgba(209, 163, 60, 0.18), rgba(226, 109, 61, 0.15) 50%, rgba(10, 107, 95, 0.16));
        opacity: 0.4;
        pointer-events: none;
    }

    .hero h1 {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        letter-spacing: 0.02em;
        margin-bottom: 0.6rem;
    }

    .hero p {
        font-size: 1.05rem;
        color: #e9e2d4;
        margin-bottom: 0;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 1.1rem;
    }

    .chip {
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.22);
        font-size: 0.78rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }

    .section-title {
        font-family: 'Playfair Display', serif;
        font-size: 1.4rem;
        margin: 0;
    }

    .card {
        background: var(--card);
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        border: 1px solid var(--line);
        box-shadow: 0 12px 40px rgba(9, 14, 27, 0.08);
    }

    .card + .card {
        margin-top: 1rem;
    }

    .muted {
        color: var(--muted);
        font-size: 0.9rem;
    }

    .kpi {
        font-size: 1.9rem;
        font-weight: 600;
        color: var(--accent);
    }

    .status {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        font-weight: 600;
    }

    .status-ok {
        color: #0a5c36;
        background: rgba(60, 179, 113, 0.15);
        border: 1px solid rgba(60, 179, 113, 0.3);
    }

    .status-warn {
        color: #8a4b16;
        background: rgba(226, 109, 61, 0.18);
        border: 1px solid rgba(226, 109, 61, 0.3);
    }

    .status-critical {
        color: #7a1111;
        background: rgba(197, 48, 48, 0.16);
        border: 1px solid rgba(197, 48, 48, 0.3);
    }

    .footer {
        margin-top: 2.8rem;
        padding: 1.2rem 1.5rem;
        background: #0c1426;
        color: #f7f3ea;
        border-radius: 14px;
        text-align: center;
        letter-spacing: 0.05em;
        font-size: 0.9rem;
    }

    .footer strong {
        color: var(--accent-3);
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>Aerospace AI Predictive Maintenance</h1>
        <p>Autonomous fault detection, remaining‑life forecasting, and quantum‑aware optimization for next‑gen engine health.</p>
        <div class="chip-row">
            <span class="chip">Digital Twin</span>
            <span class="chip">Anomaly Detection</span>
            <span class="chip">RUL Prediction</span>
            <span class="chip">Quantum Simulation</span>
            <span class="chip">Maintenance Intelligence</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

scaled, data = preprocess_data()
data, anomalies = detect_faults(data)
status = maintenance_decision(len(anomalies))
quantum = run_quantum_model()
rul = predict_rul(data)

window = st.sidebar.slider("Display Window", 50, len(data), 220)
show_raw = st.sidebar.toggle("Show Raw Data Table", value=False)
show_anomalies = st.sidebar.toggle("Show Anomalies Table", value=True)
show_quantum = st.sidebar.toggle("Show Quantum Output", value=True)

data_view = data.tail(window)
anomalies_view = anomalies.loc[anomalies.index.isin(data_view.index)]
health_score = round(100 - (len(anomalies) / len(data)) * 100, 1)

status_class = "status-ok"
if "CRITICAL" in status:
    status_class = "status-critical"
elif "WARNING" in status:
    status_class = "status-warn"

st.markdown(" ")

metrics_left, metrics_right, metrics_third = st.columns([1, 1, 1])
with metrics_left:
    st.markdown(
        f"""
        <div class="card">
            <div class="muted">System Health Score</div>
            <div class="kpi">{health_score}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with metrics_right:
    st.markdown(
        f"""
        <div class="card">
            <div class="muted">Total Anomalies</div>
            <div class="kpi">{len(anomalies)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with metrics_third:
    st.markdown(
        f"""
        <div class="card">
            <div class="muted">Maintenance Status</div>
            <div style="margin-top: 0.6rem;">
                <span class="status {status_class}">{status}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(" ")

left, right = st.columns([1.4, 1])
with left:
    st.markdown(
        """
        <div class="card">
            <p class="section-title">Thermal Behavior</p>
            <div class="muted">Temperature trend with anomaly onset in the selected window.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    fig = px.line(data_view, y="temperature")
    fig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#0c1224"),
        title="Temperature Monitoring",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown(
        """
        <div class="card">
            <p class="section-title">Operational Snapshot</p>
            <div class="muted">Live signals for current operating cycle.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(data_view.tail(10), use_container_width=True)

st.markdown(" ")

col_a, col_b = st.columns([1, 1])
with col_a:
    st.markdown(
        """
        <div class="card">
            <p class="section-title">Detected Anomalies</p>
            <div class="muted">Isolation Forest flagged deviations across sensors.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if show_anomalies:
        st.dataframe(anomalies_view, use_container_width=True)
    else:
        st.info("Anomaly table hidden from sidebar controls.")

with col_b:
    st.markdown(
        """
        <div class="card">
            <p class="section-title">Remaining Useful Life</p>
            <div class="muted">Predicted cycles for the last five windows.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(rul)

st.markdown(" ")

if show_quantum:
    quantum_df = pd.DataFrame(
        {"state": list(quantum.keys()), "counts": list(quantum.values())}
    )
    st.markdown(
        """
        <div class="card">
            <p class="section-title">Quantum Optimization Output</p>
            <div class="muted">Distribution of measured states from the quantum circuit.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    qfig = px.bar(quantum_df, x="state", y="counts", color="state")
    qfig.update_layout(
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#0c1224"),
        showlegend=False,
    )
    st.plotly_chart(qfig, use_container_width=True)

if show_raw:
    st.markdown(
        """
        <div class="card">
            <p class="section-title">Raw Sensor Data</p>
            <div class="muted">Complete dataset with anomaly labels.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.dataframe(data, use_container_width=True)

st.markdown(
    """
    <div class="footer">
        Built for aerospace-grade predictive intelligence.
        <br/>
        <strong>Muniraju AjithKumar</strong>
    </div>
    """,
    unsafe_allow_html=True,
)
