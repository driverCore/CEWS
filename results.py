from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def to_dataframe(results_payload: Dict) -> pd.DataFrame:
    df = pd.DataFrame(results_payload.get("events", []))
    if df.empty:
        return df
    df = df.sort_values("step").reset_index(drop=True)
    return df


def build_waterfall_plot(df: pd.DataFrame) -> go.Figure:
    channels = sorted(df["uav_channel"].unique().tolist())
    times = df["time_s"].to_numpy()

    # Background noise floor with bright occupancy where UAV is present.
    z = np.full((len(channels), len(times)), -22.5, dtype=float)
    channel_idx = {ch: i for i, ch in enumerate(channels)}
    for t_i, ch in enumerate(df["uav_channel"].tolist()):
        z[channel_idx[ch], t_i] = -5.0

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=times,
            y=channels,
            colorscale=[
                [0.0, "#0a9396"],
                [0.55, "#5e548e"],
                [1.0, "#ffe600"],
            ],
            zmin=-22.5,
            zmax=-5.0,
            colorbar=dict(title="Power (dBm)"),
        )
    )

    fig.update_layout(
        title="FHSS Waterfall Telemetry",
        xaxis_title="Time (s)",
        yaxis_title="Channel Index",
        template="plotly_dark",
        height=430,
    )
    return fig


def build_spectrum_battle_history(df: pd.DataFrame, window_s: float = 1.2) -> go.Figure:
    if df.empty:
        return go.Figure()

    # Paper-style convergence window for visualizing lock behavior.
    end_t = float(df["time_s"].max())
    start_t = max(0.0, end_t - window_s)
    window_df = df[df["time_s"] >= start_t]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=window_df["time_s"],
            y=window_df["uav_freq_ghz"],
            mode="lines+markers",
            name="UAV Actual",
            line=dict(color="#2f80ed", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=window_df["time_s"],
            y=window_df["pred_freq_ghz"],
            mode="lines+markers",
            name="Jammer Prediction",
            line=dict(color="#ff9f1c", width=2),
        )
    )

    fig.update_layout(
        title="Spectrum Battle Plot (1.2s Convergence Window)",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (GHz)",
        template="plotly_dark",
        height=430,
    )
    return fig


def build_learning_curve(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time_s"],
            y=df["cumulative_reward"],
            mode="lines",
            name="Cumulative Reward",
            line=dict(color="#39ff14", width=3),
        )
    )
    fig.update_layout(
        title="Learning Curve: Cumulative Reward vs Time",
        xaxis_title="Time (s)",
        yaxis_title="Cumulative Reward",
        template="plotly_dark",
        height=430,
    )
    return fig


def build_impact_metrics(df: pd.DataFrame) -> go.Figure:
    # Degradation is measured relative to the strongest observed link condition.
    baseline = float(df["sinr_db"].max()) if not df.empty else 0.0
    df2 = df.copy()
    df2["sinr_degradation_db"] = baseline - df2["sinr_db"]

    crossover_candidates = df2[df2["pdr_pct"] <= 20.0]
    crossover = crossover_candidates.iloc[0] if not crossover_candidates.empty else None

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=df2["time_s"],
            y=df2["sinr_degradation_db"],
            name="SINR Degradation (dB)",
            line=dict(color="#ff6b6b", width=2),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df2["time_s"],
            y=df2["pdr_pct"],
            name="PDR (%)",
            line=dict(color="#4cc9f0", width=3),
        ),
        secondary_y=True,
    )

    if crossover is not None:
        fig.add_vline(x=float(
            crossover["time_s"]), line_width=2, line_dash="dash", line_color="#ffd60a")
        fig.add_annotation(
            x=float(crossover["time_s"]),
            y=float(crossover["pdr_pct"]),
            text="Crossover Event",
            showarrow=True,
            arrowhead=2,
            font=dict(color="#ffd60a"),
            bgcolor="#111111",
        )

    fig.update_yaxes(title_text="SINR Degradation (dB)", secondary_y=False)
    fig.update_yaxes(title_text="PDR (%)", secondary_y=True, range=[0, 100])

    fig.update_layout(
        title="Impact Metrics (The DoS Crossover)",
        xaxis_title="Time (s)",
        template="plotly_dark",
        height=430,
    )
    return fig
