"""Interactive Plotly charts for the dataset-exploration page."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

import config


def _to_div(fig, div_id: str) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={"displaylogo": False, "responsive": True},
    )


def build_dataset_charts(df: pd.DataFrame) -> dict[str, str]:
    """Return HTML snippets for four interactive exploratory charts."""
    charts: dict[str, str] = {}

    # 1. Target distribution
    fig = go.Figure(
        go.Histogram(x=df[config.TARGET], nbinsx=60, marker_color="#2b6cb0", name="Districts")
    )
    fig.add_vline(x=config.TARGET_CAP, line_dash="dash", line_color="#e53e3e",
                  annotation_text="Cap 500k", annotation_position="top right")
    fig.update_layout(
        title="Distribution of median house value (USD)",
        xaxis_title="Median house value (USD)",
        yaxis_title="Number of districts",
        template="plotly_white",
        height=380,
        margin=dict(l=55, r=20, t=60, b=50),
        showlegend=False,
    )
    charts["target_hist"] = _to_div(fig, "chart-target-hist")

    # 2. Income vs value (subsampled for speed)
    sample = df.sample(n=min(3000, len(df)), random_state=config.RANDOM_STATE)
    fig = go.Figure()
    for ocean, group in sample.groupby("ocean_proximity"):
        fig.add_trace(go.Scatter(
            x=group["median_income"], y=group[config.TARGET], mode="markers",
            name=str(ocean), marker=dict(size=5, opacity=0.55),
        ))
    fig.update_layout(
        title="Median income vs house value by ocean proximity",
        xaxis_title="Median income",
        yaxis_title="Median house value (USD)",
        template="plotly_white",
        height=420,
        legend_title_text="Ocean proximity",
        margin=dict(l=55, r=20, t=60, b=50),
    )
    charts["income_scatter"] = _to_div(fig, "chart-income-scatter")

    # 3. Median value by ocean proximity
    med = df.groupby("ocean_proximity")[config.TARGET].median().sort_values(ascending=False)
    counts = df["ocean_proximity"].value_counts()
    fig = go.Figure(go.Bar(
        x=med.index.astype(str), y=med.values,
        text=[f"${v:,.0f}" for v in med.values], textposition="outside",
        marker_color=["#2b6cb0", "#319795", "#38a169", "#805ad5", "#dd6b20"][: len(med)],
        customdata=[int(counts.get(k, 0)) for k in med.index],
        hovertemplate="%{x}<br>Median value: $%{y:,.0f}<br>Districts: %{customdata}<extra></extra>",
    ))
    fig.update_layout(
        title="Median house value by ocean proximity",
        xaxis_title="Ocean proximity",
        yaxis_title="Median house value (USD)",
        template="plotly_white",
        height=380,
        margin=dict(l=55, r=20, t=60, b=50),
    )
    charts["ocean_bar"] = _to_div(fig, "chart-ocean-bar")

    # 4. Geographic bubble chart
    geo_sample = df.sample(n=min(4000, len(df)), random_state=config.RANDOM_STATE)
    fig = go.Figure(go.Scatter(
        x=geo_sample["longitude"], y=geo_sample["latitude"], mode="markers",
        marker=dict(
            size=np.sqrt(geo_sample["population"].clip(lower=1)) / 2.2,
            color=geo_sample[config.TARGET], colorscale="Viridis", showscale=True,
            colorbar=dict(title="Median value (USD)"), opacity=0.6, line=dict(width=0),
        ),
        text=[f"${v:,.0f}" for v in geo_sample[config.TARGET]],
        hovertemplate="Lon %{x:.2f}, Lat %{y:.2f}<br>Value %{text}<extra></extra>",
        name="Districts",
    ))
    fig.update_layout(
        title="Where are the expensive districts? (bubble size = population)",
        xaxis_title="Longitude (degrees)",
        yaxis_title="Latitude (degrees)",
        template="plotly_white",
        height=480,
        margin=dict(l=55, r=20, t=60, b=50),
    )
    charts["geo_bubble"] = _to_div(fig, "chart-geo-bubble")

    # 5. Correlation with target
    corr = df[config.NUMERIC_FEATURES].corrwith(df[config.TARGET]).sort_values()
    fig = go.Figure(go.Bar(
        x=corr.values, y=corr.index.astype(str), orientation="h",
        marker_color=["#e53e3e" if v < 0 else "#2b6cb0" for v in corr.values],
        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title="Correlation of numeric features with median house value",
        xaxis_title="Pearson correlation",
        yaxis_title="",
        template="plotly_white",
        height=380,
        margin=dict(l=130, r=20, t=60, b=50),
    )
    charts["corr_bar"] = _to_div(fig, "chart-corr-bar")

    return charts
