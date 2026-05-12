import time
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from results import (
    build_impact_metrics,
    build_learning_curve,
    build_spectrum_battle_history,
    build_waterfall_plot,
    to_dataframe,
)


API_BASE = "http://127.0.0.1:8000"
CHANNEL_COUNT = 20
START_REQUEST_TIMEOUT = 60
API_REQUEST_TIMEOUT = 10
# Reduce stored events to avoid memory pressure that can crash the browser
MAX_EVENTS_STORED = 600
# Number of rows to keep in the live returns queue (acts as a FIFO)
MAX_RETURNS_QUEUE = 10


def init_state() -> None:
    # Session-level runtime state for continuous polling and post-run rendering.
    if "run_active" not in st.session_state:
        st.session_state.run_active = False
    if "run_id" not in st.session_state:
        st.session_state.run_id = None
    if "last_step" not in st.session_state:
        st.session_state.last_step = 0
    if "events" not in st.session_state:
        st.session_state.events = []
    if "show_results" not in st.session_state:
        st.session_state.show_results = False
    if "returns_queue" not in st.session_state:
        # Each entry: {"step": int, "reward": float, "cumulative": float}
        st.session_state.returns_queue = []
    if "last_rendered_step" not in st.session_state:
        st.session_state.last_rendered_step = -1
    if "live_spectrum_fig" not in st.session_state:
        st.session_state.live_spectrum_fig = None
    if "live_quality_fig" not in st.session_state:
        st.session_state.live_quality_fig = None
    if "live_spectrum_chart_data" not in st.session_state:
        st.session_state.live_spectrum_chart_data = pd.DataFrame(
            columns=["UAV Actual", "Jammer Prediction"])
    if "live_quality_chart_data" not in st.session_state:
        st.session_state.live_quality_chart_data = pd.DataFrame(
            columns=["SNR (dB)", "PDR (%)"])


def _tail_events(events: List[Dict], limit: int = 240) -> List[Dict]:
    if len(events) <= limit:
        return events
    return events[-limit:]


def cyber_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Space+Mono:wght@400;700&display=swap');
        :root {
            --bg: #080b10;
            --panel: #101722;
            --panel-alt: #131d2c;
            --neon: #39ff14;
            --orange: #ff8c00;
            --slate: #6c7a89;
            --text: #eaf2ff;
            --danger: #ff3b30;
        }
        .stApp {
            background: radial-gradient(circle at 20% 20%, #112233 0%, #080b10 35%, #05070b 100%);
            color: var(--text);
            font-family: 'Rajdhani', sans-serif;
        }
        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f1722 0%, #0a111a 100%);
            border-right: 1px solid #203047;
        }
        .mission-title {
            font-family: 'Space Mono', monospace;
            letter-spacing: 0.08em;
            color: #7dd3fc;
            margin-bottom: 0.2rem;
        }
        .status-box {
            max-height: 360px;
            overflow-y: auto;
            background: #0e1621;
            border: 1px solid #2b3e54;
            border-radius: 8px;
            padding: 10px;
        }
        .locked { color: var(--neon); font-weight: 700; }
        .searching { color: #ffb703; font-weight: 700; }
        .reward { color: #00ff85; }
        .penalty { color: var(--danger); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def api_post(path: str, payload: Dict) -> Dict:
    res = requests.post(f"{API_BASE}{path}", json=payload,
                        timeout=START_REQUEST_TIMEOUT)
    res.raise_for_status()
    return res.json()


def api_get(path: str, params: Dict = None) -> Dict:
    res = requests.get(f"{API_BASE}{path}", params=params,
                       timeout=API_REQUEST_TIMEOUT)
    res.raise_for_status()
    return res.json()


def render_live_chart(events: List[Dict], chart_placeholder):
    if not events:
        chart_placeholder.info("Awaiting telemetry stream...")
        return

    df = pd.DataFrame(_tail_events(events))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time_s"],
            y=df["uav_freq_ghz"],
            mode="lines+markers",
            connectgaps=True,
            line=dict(color="#2f80ed", width=3),
            name="UAV Actual",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["time_s"],
            y=df["pred_freq_ghz"],
            mode="lines+markers",
            connectgaps=True,
            line=dict(color="#ff8c00", width=3),
            name="Jammer Prediction",
        )
    )
    fig.update_layout(
        title="Spectrum Battle (Live)",
        template="plotly_dark",
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="Time (s)",
        yaxis_title="Frequency (GHz)",
        uirevision="live-spectrum",
    )
    chart_placeholder.plotly_chart(
        fig,
        use_container_width=True,
        key=f"live-spectrum-{st.session_state.run_id}",
    )


def render_legend(events: List[Dict], legend_placeholder, accuracy_placeholder):
    if not events:
        legend_placeholder.markdown(
            '<div class="status-box">No events yet.</div>', unsafe_allow_html=True)
        accuracy_placeholder.progress(0, text="Pattern Lock Accuracy: 0.0%")
        return

    # Keep the feed compact while preserving latest tactical context.
    latest = events[-60:]
    lines = []
    for e in reversed(latest):
        if e["status"] == "LOCKED":
            line = f"<div><span class='locked'>LOCKED</span> | <span class='reward'>+Reward</span> | t={e['time_s']:.3f}s</div>"
        else:
            line = f"<div><span class='searching'>SEARCHING</span> | <span class='penalty'>-Penalty</span> | t={e['time_s']:.3f}s</div>"
        lines.append(line)

    legend_html = "<div class='status-box'>" + "".join(lines) + "</div>"
    legend_placeholder.markdown(legend_html, unsafe_allow_html=True)

    accuracy = float(events[-1]["accuracy_pct"])
    accuracy_placeholder.progress(
        min(max(int(accuracy), 0), 100), text=f"Pattern Lock Accuracy: {accuracy:.1f}%")


def render_live_metrics_table(events: List[Dict], table_placeholder) -> None:
    if not events:
        metric_df = pd.DataFrame(
            [
                {"Metric": "UAV Channel", "Live Value": "-"},
                {"Metric": "Chosen Action", "Live Value": "-"},
                {"Metric": "Locked/Jammed", "Live Value": "-"},
                {"Metric": "Reward", "Live Value": "-"},
                {"Metric": "Accuracy (%)", "Live Value": "-"},
                {"Metric": "Epsilon", "Live Value": "-"},
                {"Metric": "SNR (dB)", "Live Value": "-"},
                {"Metric": "PDR (%)", "Live Value": "-"},
            ]
        )
        table_placeholder.table(metric_df)
        return

    latest = events[-1]
    actual_channel = int(latest["uav_channel"])
    chosen_action = int(latest["pred_channel"])
    # Scale channel indices (0..CHANNEL_COUNT-1) to 0..100
    actual_channel_pct = int(round(actual_channel / (CHANNEL_COUNT - 1) * 100))
    chosen_action_pct = int(round(chosen_action / (CHANNEL_COUNT - 1) * 100))
    lock_state = "JAMMED" if latest["status"] == "LOCKED" else "NO"
    sinr_db = float(latest["sinr_db"])
    pdr_pct = float(latest["pdr_pct"])
    reward = float(latest["reward"])
    accuracy = float(latest.get("accuracy_pct", 0.0))
    epsilon = float(latest.get("epsilon", 0.0))

    metric_df = pd.DataFrame(
        [
            {"Metric": "UAV Channel (0-100)",
             "Live Value": f"{actual_channel_pct}"},
            {
                "Metric": "Chosen Action",
                "Live Value": f"{chosen_action_pct}",
            },
            {"Metric": "Locked/Jammed", "Live Value": lock_state},
            {"Metric": "Reward", "Live Value": f"{reward:.2f}"},
            {"Metric": "Accuracy (%)", "Live Value": f"{accuracy:.1f}"},
            {"Metric": "Epsilon", "Live Value": f"{epsilon:.3f}"},
            {"Metric": "SNR (dB)", "Live Value": f"{sinr_db:.2f}"},
            {"Metric": "PDR (%)", "Live Value": f"{pdr_pct:.1f}"},
        ]
    )
    table_placeholder.table(metric_df)


def render_reward_penalty_table(events: List[Dict], panel_placeholder) -> None:
    # Use a dedicated fixed-size FIFO queue in session state for the returns table
    queue = st.session_state.get("returns_queue", [])

    # Use the placeholder returned by empty() so we fully replace prior content
    try:
        ph = panel_placeholder.empty()
    except Exception:
        # Fallback: if we cannot empty, render normally (may append)
        ph = panel_placeholder

    with ph:
        if not queue:
            st.markdown(
                '<div class="status-box">No return history yet.</div>', unsafe_allow_html=True)
            return

        latest = queue[-1]

        rows = []
        # Display newest first
        for entry in reversed(queue):
            delta = float(entry.get("reward", 0.0))
            cumulative = float(entry.get("cumulative", 0.0))
            status_label = "Reward" if delta >= 0 else "Penalty"
            delta_label = f"+{delta:.2f}" if delta >= 0 else f"{delta:.2f}"
            rows.append(
                {
                    "Step": int(entry.get("step", 0)),
                    "Outcome": status_label,
                    "Delta": delta_label,
                    "Cumulative": f"{cumulative:.2f}",
                }
            )

        summary_html = f"""
        <div class="status-box">
            <div style="margin-bottom: 10px;">
                <div style="font-size: 13px; color: #7dd3fc; font-weight: 700; letter-spacing: 0.04em;">LIVE RETURNS</div>
                <div style="font-size: 24px; font-weight: 700; color: {'#39ff14' if float(latest['cumulative']) >= 0 else '#ff6b6b'};">
                    {float(latest['cumulative']):+.2f}
                </div>
                <div style="font-size: 12px; color: #a8b3c7;">Last step: {('+' if float(latest['reward']) >= 0 else '')}{float(latest['reward']):.2f}</div>
            </div>
        </div>
        """

        st.markdown(summary_html, unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(rows),
            width='stretch',
            hide_index=True,
        )


def render_final_analytics_suite(results_placeholder) -> None:
    results_placeholder.subheader("Final Analytics Suite")

    if not st.session_state.show_results:
        results_placeholder.info(
            "Final analytics will appear here when the simulation completes."
        )
        return

    try:
        payload = api_get("/simulation/results")
    except Exception as exc:
        results_placeholder.error(f"Unable to fetch final results: {exc}")
        return

    df = to_dataframe(payload)
    if df.empty:
        results_placeholder.warning("No simulation data available.")
        return

    results_placeholder.plotly_chart(
        build_waterfall_plot(df), use_container_width=True, key="final-waterfall"
    )
    results_placeholder.plotly_chart(
        build_spectrum_battle_history(df, window_s=4.0),
        use_container_width=True,
        key="final-spectrum-battle",
    )
    results_placeholder.plotly_chart(
        build_learning_curve(df), use_container_width=True, key="final-learning-curve"
    )
    results_placeholder.plotly_chart(
        build_impact_metrics(df), use_container_width=True, key="final-impact-metrics"
    )


def render_live_quality_chart(events: List[Dict], chart_placeholder) -> None:
    if not events:
        chart_placeholder.info("Awaiting telemetry stream...")
        return

    df = pd.DataFrame(_tail_events(events))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time_s"],
            y=df["sinr_db"],
            mode="lines+markers",
            connectgaps=True,
            name="SNR (dB)",
            line=dict(color="#00d1ff", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["time_s"],
            y=df["pdr_pct"],
            mode="lines+markers",
            connectgaps=True,
            name="PDR (%)",
            line=dict(color="#39ff14", width=3),
            yaxis="y2",
        )
    )
    fig.update_layout(
        title="Link Quality (Live)",
        template="plotly_dark",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="Time (s)",
        yaxis=dict(title="SNR (dB)"),
        yaxis2=dict(
            title="PDR (%)",
            overlaying="y",
            side="right",
            range=[0, 100],
        ),
        uirevision="live-quality",
    )
    chart_placeholder.plotly_chart(
        fig,
        use_container_width=True,
        key=f"live-quality-{st.session_state.run_id}",
    )


@st.fragment(run_every="1s")
def render_live_session(chart_placeholder, quality_placeholder, returns_placeholder) -> None:
    try:
        live = api_get(
            "/simulation/live", params={"since_step": st.session_state.last_step})
    except Exception as exc:
        chart_placeholder.error(f"Live telemetry error: {exc}")
        st.session_state.run_active = False
        return

    new_events = live.get("events", [])
    if new_events:
        st.session_state.events.extend(new_events)
        # Trim stored events to avoid unbounded memory growth which can crash Streamlit
        if len(st.session_state.events) > MAX_EVENTS_STORED:
            st.session_state.events = st.session_state.events[-MAX_EVENTS_STORED:]
        st.session_state.last_step = int(new_events[-1]["step"])

        # Update the fixed-size returns queue (FIFO). Each incoming event appends one row.
        for ev in new_events:
            try:
                entry = {
                    "step": int(ev.get("step", 0)),
                    "reward": float(ev.get("reward", 0.0)),
                    "cumulative": float(ev.get("cumulative_reward", ev.get("cumulative", 0.0)))
                }
            except Exception:
                # Fallback if fields are missing or malformed
                entry = {"step": 0, "reward": 0.0, "cumulative": 0.0}
            st.session_state.returns_queue.append(entry)
            # Enforce queue size
            if len(st.session_state.returns_queue) > MAX_RETURNS_QUEUE:
                # pop oldest
                st.session_state.returns_queue.pop(0)

    # Do not redraw the live panels unless a new step arrived.
    # This prevents Streamlit from remounting charts/tables on every fragment tick.
    if not new_events and st.session_state.last_rendered_step == st.session_state.last_step:
        if live.get("status") == "completed":
            st.session_state.run_active = False
            st.session_state.show_results = True
            st.rerun()
        return

    try:
        render_live_chart(
            st.session_state.events,
            chart_placeholder,
        )
    except Exception as exc:
        chart_placeholder.error(f"Live chart error: {exc}")

    try:
        render_live_quality_chart(
            st.session_state.events,
            quality_placeholder,
        )
    except Exception as exc:
        quality_placeholder.error(f"Live quality chart error: {exc}")

    try:
        render_reward_penalty_table(
            st.session_state.events,
            returns_placeholder,
        )
    except Exception as exc:
        returns_placeholder.error(f"Returns panel error: {exc}")

    st.session_state.last_rendered_step = st.session_state.last_step

    if live.get("status") == "completed":
        st.session_state.run_active = False
        st.session_state.show_results = True
        st.rerun()


def render_live_hop_strip(events: List[Dict], chart_placeholder, window_s: float = 5.0) -> None:
    if not events:
        chart_placeholder.info("Awaiting telemetry stream...")
        return

    df = pd.DataFrame(events)
    end_t = float(df["time_s"].max())
    start_t = max(0.0, end_t - window_s)
    window_df = df[df["time_s"] >= start_t].copy()

    if window_df.empty:
        chart_placeholder.info("Awaiting telemetry stream...")
        return

    channels = list(range(CHANNEL_COUNT))
    times = window_df["time_s"].round(4).tolist()
    z = [[0.0 for _ in times] for _ in channels]

    for col_idx, channel in enumerate(window_df["uav_channel"].astype(int).tolist()):
        if 0 <= channel < len(channels):
            z[channel][col_idx] = 1.0

    # Map channel indices (0..CHANNEL_COUNT-1) to 0..100 for y-axis labels
    y_labels = [int(round(c / (CHANNEL_COUNT - 1) * 100)) for c in channels]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=times,
            y=y_labels,
            colorscale=[
                [0.0, "#08111f"],
                [0.55, "#1f4e79"],
                [1.0, "#39ff14"],
            ],
            zmin=0.0,
            zmax=1.0,
            showscale=False,
        )
    )
    fig.update_layout(
        title="Rolling Hop Sequence (Live)",
        template="plotly_dark",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="Time (s)",
        yaxis_title="Channel (0-100)",
    )
    chart_placeholder.plotly_chart(
        fig,
        use_container_width=True,
        key=f"live-hop-strip-{st.session_state.run_id}",
    )


def main():
    st.set_page_config(page_title="DTR Project Mission Control", layout="wide")
    init_state()
    cyber_style()

    st.markdown("<h1 class='mission-title'>DTR // RL-BASED COGNITIVE JAMMING</h1>",
                unsafe_allow_html=True)

    with st.sidebar:
        st.header("Tactical Mission Parameters")

        hop_rate = st.slider("Drone Hop Rate (Hz)",
                             min_value=1, max_value=100, value=20)
        duration_s = st.slider("Simulation Duration (s)",
                               min_value=0.5, max_value=60.0, value=1.2, step=0.1)
        prng_seed = st.number_input(
            "PRNG Deterministic Seed", min_value=0, max_value=2**31 - 1, value=22, step=1)
        jammer_latency = st.slider(
            "Jammer Hardware Latency (ms)", min_value=0.0, max_value=5.0, value=1.0, step=0.1)
        learning_rate = st.slider(
            "DQN Learning Rate", min_value=0.0001, max_value=0.01, value=0.001, step=0.0001)
        defense_mode = st.toggle("Defense Mode (QRNG)", value=False)

        start = st.button("Initiate Attack Sequence",
                          type="primary", width='stretch')

        if start:
            cfg = {
                "hop_rate_hz": hop_rate,
                "duration_s": duration_s,
                "prng_seed": int(prng_seed),
                "jammer_latency_ms": jammer_latency,
                "learning_rate": learning_rate,
                "defense_mode": defense_mode,
            }
            try:
                current = api_get("/simulation/status")
                if current.get("status") == "running":
                    resp = {"run_id": current.get(
                        "run_id"), "status": "running"}
                    st.info(
                        "A simulation is already running. Re-attaching to live telemetry.")
                else:
                    resp = api_post("/simulation/start", cfg)
                st.session_state.run_active = True
                st.session_state.show_results = False
                st.session_state.run_id = resp["run_id"]
                st.session_state.last_step = 0
                st.session_state.events = []
            except requests.exceptions.Timeout:
                try:
                    current = api_get("/simulation/status")
                except Exception:
                    current = {"status": "idle"}

                if current.get("status") == "running" and current.get("run_id"):
                    resp = {"run_id": current.get(
                        "run_id"), "status": "running"}
                    st.info(
                        "The simulation started but the start response timed out. Re-attaching to live telemetry.")
                else:
                    st.error(
                        "Simulation start timed out before the backend confirmed the run. Try again in a moment.")
                    return
                st.session_state.run_active = True
                st.session_state.show_results = False
                st.session_state.run_id = resp["run_id"]
                st.session_state.last_step = 0
                st.session_state.events = []
            except Exception as exc:
                st.error(f"Failed to start simulation: {exc}")

    # Small debug aids to confirm events arrive during live runs.
    st.sidebar.markdown("**Debug**")
    st.sidebar.write("EVENTS COUNT:", len(st.session_state.events))
    if st.session_state.events:
        st.sidebar.write("LAST EVENT:", st.session_state.events[-1])

    # Live dashboard stays mounted so the last simulation state remains visible after completion.
    live_header = "Live Execution Phase" if st.session_state.run_active else "Live Execution Phase (completed)"
    st.subheader(live_header)
    col1, col2 = st.columns([2.1, 1])

    with col1:
        chart_placeholder = st.empty()
        quality_placeholder = st.empty()

    # Create a single persistent placeholder in the right column. Using
    # `col2.empty()` ensures all updates replace the same element instead of
    # creating new stacked containers on each rerun.
    returns_placeholder = col2.empty()

    if st.session_state.run_active:
        render_live_session(chart_placeholder,
                            quality_placeholder, returns_placeholder)
    else:
        render_live_chart(st.session_state.events, chart_placeholder)
        render_live_quality_chart(st.session_state.events, quality_placeholder)
        render_reward_penalty_table(
            st.session_state.events, returns_placeholder)

    st.divider()
    final_results_placeholder = st.container()
    render_final_analytics_suite(final_results_placeholder)


if __name__ == "__main__":
    main()
