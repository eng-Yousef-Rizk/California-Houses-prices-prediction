"""Exploratory data analysis: 12 analytical questions, 8 chart types, insights.

Every figure answers a written question and is saved to ``artifacts/figures``;
the answers (with the numbers behind them) are saved to
``reports/eda_report.json`` and surfaced by the web application.

Run:  python -m src.eda
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import data

PALETTE = ["#2b6cb0", "#dd6b20", "#38a169", "#805ad5", "#e53e3e", "#319795"]


def _save(fig, name: str) -> str:
    path = config.FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return f"figures/{name}"


def _money(value: float) -> str:
    return f"${value:,.0f}"


def run_eda() -> dict:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = data.load_clean()
    target = config.TARGET
    questions: list[dict] = []

    # ------------------------------------------------------------------ Q1
    capped = int((df[target] >= config.TARGET_CAP).sum())
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.hist(df[target], bins=60, color=PALETTE[0], edgecolor="white")
    ax.axvline(config.TARGET_CAP, color=PALETTE[4], ls="--", lw=1.5,
               label=f"Cap at {_money(config.TARGET_CAP)} ({capped:,} districts)")
    ax.axvline(df[target].median(), color=PALETTE[1], ls=":", lw=1.8,
               label=f"Median {_money(df[target].median())}")
    ax.set_title("Q1 - How is the target (median house value) distributed?")
    ax.set_xlabel("Median house value (USD)")
    ax.set_ylabel("Number of districts")
    ax.legend()
    ax.grid(alpha=0.25)
    fig_name = _save(fig, "01_target_histogram.png")
    questions.append({
        "id": "Q1",
        "question": "How is the median house value distributed, and is it capped?",
        "chart_types": ["histogram"],
        "figures": [fig_name],
        "answer": (
            f"Right-skewed, mean {_money(df[target].mean())} and median {_money(df[target].median())}; "
            f"{capped:,} districts ({capped / len(df) * 100:.1f}%) sit at the artificial cap of "
            f"{_money(config.TARGET_CAP)}. A model should not be trusted to predict above the cap."
        ),
    })

    # ------------------------------------------------------------------ Q2
    corr_income = float(df["median_income"].corr(df[target]))
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.scatter(df["median_income"], df[target], s=7, alpha=0.18, color=PALETTE[0], edgecolors="none")
    coef = np.polyfit(df["median_income"], df[target], 1)
    xs = np.linspace(df["median_income"].min(), df["median_income"].max(), 100)
    ax.plot(xs, coef[0] * xs + coef[1], color=PALETTE[4], lw=2.4,
            label=f"Linear fit: +{_money(coef[0])} per income unit")
    ax.set_title("Q2 - How strongly does median income drive house value?")
    ax.set_xlabel("Median income (tens of thousands of USD)")
    ax.set_ylabel("Median house value (USD)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig_name = _save(fig, "02_income_vs_value.png")
    questions.append({
        "id": "Q2",
        "question": "How strongly does median income drive house value?",
        "chart_types": ["scatter"],
        "figures": [fig_name],
        "answer": (
            f"Pearson r = {corr_income:.3f}, by far the strongest numeric signal; each extra income unit "
            f"is associated with about {_money(coef[0])} more median value, and the cloud flattens at the cap."
        ),
    })

    # ------------------------------------------------------------------ Q3
    ocean_price = df.groupby("ocean_proximity")[target].median().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(ocean_price.index.astype(str), ocean_price.values,
                  color=[PALETTE[i % len(PALETTE)] for i in range(len(ocean_price))])
    for bar, value in zip(bars, ocean_price.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), _money(value),
                ha="center", va="bottom", fontsize=9)
    ax.set_title("Q3 - Which ocean-proximity category has the highest median price?")
    ax.set_xlabel("Ocean proximity")
    ax.set_ylabel("Median house value (USD)")
    ax.grid(axis="y", alpha=0.25)
    fig_name = _save(fig, "03_ocean_proximity_bar.png")
    bay = float(ocean_price.get("NEAR BAY", 0))
    inland = float(ocean_price.get("INLAND", 1)) or 1.0
    questions.append({
        "id": "Q3",
        "question": "Which ocean-proximity category has the highest median house value?",
        "chart_types": ["bar"],
        "figures": [fig_name],
        "answer": (
            f"'{ocean_price.index[0]}' is highest at {_money(ocean_price.iloc[0])}, while INLAND is lowest at "
            f"{_money(float(ocean_price.get('INLAND', 0)))}; NEAR BAY is {bay / inland:.1f}x INLAND. "
            f"Categorical location is a strong predictor."
        ),
    })

    # ------------------------------------------------------------------ Q4
    shares = df["ocean_proximity"].value_counts()
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    wedges, texts, autotexts = ax.pie(
        shares.values, labels=shares.index.astype(str), autopct=lambda p: f"{p:.1f}%" if p >= 2 else "",
        startangle=90, colors=[PALETTE[i % len(PALETTE)] for i in range(len(shares))],
        wedgeprops={"edgecolor": "white"},
    )
    ax.set_title("Q4 - How are districts distributed across ocean-proximity categories?")
    fig_name = _save(fig, "04_ocean_proximity_pie.png")
    questions.append({
        "id": "Q4",
        "question": "How are districts distributed across ocean-proximity categories?",
        "chart_types": ["pie"],
        "figures": [fig_name],
        "answer": (
            f"{shares.index[0]} ({shares.iloc[0] / len(df) * 100:.1f}%) and {shares.index[1]} "
            f"({shares.iloc[1] / len(df) * 100:.1f}%) dominate; ISLAND has only {int(shares.get('ISLAND', 0))} "
            f"districts, so its price estimate is unreliable and the encoder must tolerate rare categories."
        ),
    })

    # ------------------------------------------------------------------ Q5
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    sc = ax.scatter(
        df["longitude"], df["latitude"], s=df["population"] / 100,
        c=df[target] / 1000, cmap="viridis", alpha=0.55, edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Median house value (thousand USD)")
    ax.set_title("Q5 - Where are the expensive districts? (bubble size = population)")
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.grid(alpha=0.2)
    fig_name = _save(fig, "05_geographic_bubble.png")
    coastal = df[df["ocean_proximity"].isin(["NEAR BAY", "NEAR OCEAN"])]
    inland_share_high = float(
        (df[(df[target] > 300_000)]["ocean_proximity"] == "INLAND").mean() * 100
    )
    questions.append({
        "id": "Q5",
        "question": "Where in California are the expensive districts located?",
        "chart_types": ["bubble"],
        "figures": [fig_name],
        "answer": (
            f"High values cluster on the coast (Bay Area and Los Angeles/San Diego); among districts above "
            f"$300k only {inland_share_high:.1f}% are INLAND. Longitude/latitude carry strong spatial signal, "
            f"so they are kept as features."
        ),
    })

    # ------------------------------------------------------------------ Q6
    lat_bands = pd.cut(df["latitude"], bins=[32, 34, 35, 36, 37, 38, 39, 42],
                       right=False)
    lat_median = df.groupby(lat_bands, observed=True)[target].median()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot([str(i) for i in lat_median.index], lat_median.values, "o-", color=PALETTE[0], lw=2.2)
    for x, y in zip(range(len(lat_median)), lat_median.values):
        ax.annotate(_money(y), (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Q6 - How does median house value change with latitude?")
    ax.set_xlabel("Latitude band (degrees north)")
    ax.set_ylabel("Median house value (USD)")
    ax.grid(alpha=0.25)
    fig_name = _save(fig, "06_latitude_line.png")
    peak_band = str(lat_median.idxmax())
    questions.append({
        "id": "Q6",
        "question": "How does median house value change with latitude?",
        "chart_types": ["line"],
        "figures": [fig_name],
        "answer": (
            f"Prices rise from the south towards the Bay Area band {peak_band} "
            f"({_money(float(lat_median.max()))}) and fall again further north, a clear non-linear spatial pattern."
        ),
    })

    # ------------------------------------------------------------------ Q7
    deciles = pd.qcut(df["median_income"], q=10, labels=False, duplicates="drop")
    income_area = df.groupby(deciles, observed=True)[target].median()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.fill_between(income_area.index, income_area.values, color=PALETTE[2], alpha=0.35, label="Median house value")
    ax.plot(income_area.index, income_area.values, "o-", color=PALETTE[2], lw=2.2)
    ax.set_title("Q7 - How does house value grow across income deciles?")
    ax.set_xlabel("Median income decile (0 = lowest, 9 = highest)")
    ax.set_ylabel("Median house value (USD)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig_name = _save(fig, "07_income_decile_area.png")
    questions.append({
        "id": "Q7",
        "question": "How does house value grow across income deciles?",
        "chart_types": ["area"],
        "figures": [fig_name],
        "answer": (
            f"Median value rises from {_money(float(income_area.iloc[0]))} in the lowest income decile to "
            f"{_money(float(income_area.iloc[-1]))} in the highest "
            f"({float(income_area.iloc[-1] / income_area.iloc[0]):.1f}x). The relationship is monotonic "
            f"and slightly concave."
        ),
    })

    # ------------------------------------------------------------------ Q8
    age_bins = pd.cut(df["housing_median_age"], bins=[0, 10, 20, 30, 40, 52],
                      labels=["1-10", "11-20", "21-30", "31-40", "41-52"])
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    age_groups = [df.loc[age_bins == b, target].values for b in age_bins.cat.categories]
    ax.boxplot(age_groups, tick_labels=list(age_bins.cat.categories), patch_artist=True,
               boxprops={"facecolor": "#bee3f8", "color": PALETTE[0]},
               medianprops={"color": PALETTE[4], "lw": 2})
    ax.set_title("Q8 - Does housing median age affect house value?")
    ax.set_xlabel("Housing median age (years)")
    ax.set_ylabel("Median house value (USD)")
    ax.grid(axis="y", alpha=0.25)
    fig_name = _save(fig, "08_age_boxplot.png")
    age_med = df.groupby(age_bins, observed=True)[target].median()
    questions.append({
        "id": "Q8",
        "question": "Does housing median age affect house value?",
        "chart_types": ["box"],
        "figures": [fig_name],
        "answer": (
            f"Weak effect: medians range only between {_money(float(age_med.min()))} and "
            f"{_money(float(age_med.max()))} across age groups, so age is a minor driver compared with "
            f"income and location."
        ),
    })

    # ------------------------------------------------------------------ Q9
    skew_cols = ["total_rooms", "total_bedrooms", "population", "households", "median_income"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.boxplot([df[c].dropna().values for c in skew_cols], tick_labels=skew_cols,
               orientation="vertical", patch_artist=True,
               boxprops={"facecolor": "#fefcbf", "color": PALETTE[1]},
               medianprops={"color": PALETTE[4], "lw": 2},
               flierprops={"marker": "o", "markersize": 2, "alpha": 0.3})
    ax.set_yscale("log")
    ax.set_title("Q9 - Which numeric features are skewed and contain extreme districts?")
    ax.set_ylabel("Value (log scale)")
    ax.grid(axis="y", alpha=0.25)
    fig_name = _save(fig, "09_outliers_boxplot.png")
    skewness = {c: round(float(df[c].skew()), 2) for c in skew_cols}
    questions.append({
        "id": "Q9",
        "question": "Which numeric features are skewed and contain extreme districts?",
        "chart_types": ["box"],
        "figures": [fig_name],
        "answer": (
            "Count features are strongly right-skewed (skewness: "
            + ", ".join(f"{k}={v}" for k, v in skewness.items())
            + "). These are valid large districts, not data errors, so they are kept and tree models "
              "handle them; ratio features reduce the skew."
        ),
    })

    # ------------------------------------------------------------------ Q10
    corr_target = (
        df[config.NUMERIC_FEATURES + [target]]
        .corr(numeric_only=True)[target]
        .drop(target)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = [PALETTE[4] if v < 0 else PALETTE[0] for v in corr_target.values]
    ax.barh(corr_target.index.astype(str), corr_target.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Q10 - Which numeric features correlate most with median house value?")
    ax.set_xlabel("Pearson correlation with median_house_value")
    ax.grid(axis="x", alpha=0.25)
    fig_name = _save(fig, "10_feature_correlation_bar.png")
    questions.append({
        "id": "Q10",
        "question": "Which numeric features correlate most with median house value?",
        "chart_types": ["bar"],
        "figures": [fig_name],
        "answer": (
            f"median_income is the strongest positive correlate (r = {corr_target['median_income']:.2f}); "
            f"total_bedrooms, total_rooms and households are moderately positive, while longitude/latitude "
            f"are negatively correlated — location matters."
        ),
    })

    # ------------------------------------------------------------------ Q11
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    corr_matrix = df[config.NUMERIC_FEATURES + [target]].corr(numeric_only=True)
    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, rotation=65, ha="right", fontsize=8)
    ax.set_yticklabels(corr_matrix.columns, fontsize=8)
    for i in range(len(corr_matrix)):
        for j in range(len(corr_matrix)):
            ax.text(j, i, f"{corr_matrix.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="black" if abs(corr_matrix.values[i, j]) < 0.6 else "white")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Q11 - How do the numeric features relate to each other?")
    fig_name = _save(fig, "11_correlation_heatmap.png")
    questions.append({
        "id": "Q11",
        "question": "How do the numeric features relate to each other (redundancy check)?",
        "chart_types": ["bar"],
        "figures": [fig_name],
        "answer": (
            f"total_rooms, total_bedrooms, households and population are strongly inter-correlated "
            f"(e.g. rooms~bedrooms r = {corr_matrix.loc['total_rooms', 'total_bedrooms']:.2f}), which is "
            f"why ratio features and regularised/tree models help; no pair is perfectly collinear."
        ),
    })

    # ------------------------------------------------------------------ Q12
    rooms_per_hh = df["total_rooms"] / df["households"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axes[0].scatter(rooms_per_hh, df[target], s=7, alpha=0.18, color=PALETTE[3], edgecolors="none")
    axes[0].set_title("Q12 - Rooms per household vs house value")
    axes[0].set_xlabel("Rooms per household")
    axes[0].set_ylabel("Median house value (USD)")
    axes[0].set_xlim(0, 15)
    axes[0].grid(alpha=0.25)

    # Before / after preprocessing illustration: raw vs standardised median_income
    raw = df["median_income"].dropna()
    z = (raw - raw.mean()) / raw.std()
    axes[1].hist(raw, bins=50, alpha=0.65, color=PALETTE[1], label="Raw median_income")
    axes[1].hist(z, bins=50, alpha=0.55, color=PALETTE[0], label="After StandardScaler (mean=0, std=1)")
    axes[1].set_title("Before vs after preprocessing")
    axes[1].set_xlabel("Value")
    axes[1].set_ylabel("Number of districts")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig_name = _save(fig, "12_rooms_and_before_after.png")

    corr_rooms = float(rooms_per_hh.corr(df[target]))
    mean_imp = data.load_raw()["total_bedrooms"].median()
    questions.append({
        "id": "Q12",
        "question": "Does crowding (rooms per household) matter, and how does preprocessing change the data?",
        "chart_types": ["scatter", "histogram"],
        "figures": [fig_name],
        "answer": (
            f"Rooms per household correlates r = {corr_rooms:.2f} with value and adds signal beyond raw "
            f"room counts. After preprocessing, StandardScaler puts median_income on a mean-0/std-1 scale "
            f"(same shape, comparable units), and the {int(data.load_raw()['total_bedrooms'].isna().sum())} "
            f"missing total_bedrooms values are imputed with the training median ({mean_imp:,.0f})."
        ),
    })

    # ------------------------------------------------------------------- Insights
    high_decile = float(income_area.iloc[-1])
    low_decile = float(income_area.iloc[0])
    top_geo = float(ocean_price.iloc[0])
    insights = [
        {
            "title": "Income is the primary price driver",
            "detail": (
                f"median_income correlates r = {corr_income:.2f} with the target and the top income decile is "
                f"{high_decile / low_decile:.1f}x more expensive than the bottom one. Any data-quality work on "
                f"income pays off most."
            ),
        },
        {
            "title": "Coastal premium is large and categorical",
            "detail": (
                f"NEAR BAY districts have a median value of {_money(bay)} vs {_money(inland)} INLAND "
                f"({bay / inland:.1f}x). Ocean proximity should always be available and never dropped."
            ),
        },
        {
            "title": "The target is artificially capped",
            "detail": (
                f"{capped:,} districts ({capped / len(df) * 100:.1f}%) are clipped at {_money(config.TARGET_CAP)}; "
                f"the model cannot distinguish luxury homes above the cap and residuals will be compressed there."
            ),
        },
        {
            "title": "Location is non-linear",
            "detail": (
                "Prices peak around the Bay Area latitude band and near the coast; trees/ensembles capture this, "
                "a plain linear model cannot without interaction terms."
            ),
        },
        {
            "title": "Ratios beat raw counts",
            "detail": (
                f"Rooms per household correlates r = {corr_rooms:.2f} with price; dividing counts by households "
                f"normalises district size and reduces the heavy skew of raw totals."
            ),
        },
        {
            "title": "Missingness is small and isolated",
            "detail": (
                f"Only total_bedrooms has missing values ({int(data.load_raw()['total_bedrooms'].isna().sum())} rows, "
                f"{data.load_raw()['total_bedrooms'].isna().mean() * 100:.1f}%), so median imputation inside the "
                f"pipeline is safe and no rows need to be dropped."
            ),
        },
    ]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "California housing districts (1990 US census)",
        "n_rows": int(len(df)),
        "n_questions": len(questions),
        "chart_types_covered": sorted({c for q in questions for c in q["chart_types"]}),
        "questions": questions,
        "insights": insights,
        "figures": [f for q in questions for f in q["figures"]],
    }
    config.EDA_REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"EDA: {len(questions)} questions, {len(report['figures'])} figures, {len(insights)} insights")
    print(f"Saved -> {config.EDA_REPORT_FILE}")
    return report


if __name__ == "__main__":
    run_eda()
