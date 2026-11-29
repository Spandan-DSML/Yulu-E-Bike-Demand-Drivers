"""
Yulu - What Drives Demand for Shared Electric Cycles? (Hypothesis Testing)
==========================================================================
Yulu's revenue dipped. Which factors actually change how many e-cycles are
rented per hour: working days, holidays, weather or season?

For each question we state a null hypothesis (H0: "no effect"), check the test's
assumptions, pick the right test and compare the p-value with alpha = 0.05.

  Question                              Test
  Working day vs weekend/holiday        Mann-Whitney U (data is not normal)
  Holiday vs non-holiday                Mann-Whitney U
  Is weather independent of season?     Chi-square test of independence
  Does demand differ across weather?    One-way ANOVA + Kruskal-Wallis
  Does demand differ across seasons?    One-way ANOVA + Kruskal-Wallis

Assumption checks: Shapiro-Wilk (normality) and Levene (equal variances).

Run:  python yulu_demand_analysis.py
Data: data/bike_sharing.csv (see README for the download link)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

ALPHA = 0.05
SEED = 42
ROOT = Path(__file__).parent
DATA = ROOT / "data" / "bike_sharing.csv"
IMAGES = ROOT / "images"
IMAGES.mkdir(exist_ok=True)
SEASONS = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER = {1: "Clear", 2: "Mist/cloudy", 3: "Light rain/snow", 4: "Heavy rain"}
TEAL, LIGHT = "#00897b", "#80cbc4"


def verdict(p: float) -> str:
    return "Reject H0 (significant effect)" if p < ALPHA else "Fail to reject H0 (no evidence of an effect)"


def check_assumptions(groups: dict) -> None:
    for name, values in groups.items():
        sample = values.sample(min(len(values), 4000), random_state=SEED)
        print(f"    Shapiro-Wilk normality, {name}: p = {stats.shapiro(sample).pvalue:.2e}")
    print(f"    Levene equal variances: p = {stats.levene(*groups.values()).pvalue:.3f}")


def two_group_test(df: pd.DataFrame, column: str, labels: dict) -> float:
    groups = {labels[k]: df.loc[df[column] == k, "count"] for k in labels}
    print(f"\nH0: {column} has no effect on hourly rentals")
    for name, values in groups.items():
        print(f"    {name}: {len(values):,} hours, mean {values.mean():.1f}, median {values.median():.0f}")
    check_assumptions(groups)
    p = stats.mannwhitneyu(*groups.values()).pvalue
    print(f"    Not normal -> Mann-Whitney U: p = {p:.3f} -> {verdict(p)}")
    return p


def many_group_test(df: pd.DataFrame, column: str, labels: dict) -> tuple[float, float]:
    groups = {labels[k]: df.loc[df[column] == k, "count"] for k in labels}
    print(f"\nH0: mean hourly rentals are the same for every {column}")
    for name, values in groups.items():
        print(f"    {name}: {len(values):,} hours, mean {values.mean():.1f}")
    check_assumptions(groups)
    p_anova = stats.f_oneway(*groups.values()).pvalue
    p_kw = stats.kruskal(*groups.values()).pvalue
    print(f"    One-way ANOVA: p = {p_anova:.2e}   Kruskal-Wallis (no normality needed): "
          f"p = {p_kw:.2e} -> {verdict(p_kw)}")
    return p_anova, p_kw


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["datetime"])
    print(f"Loaded {len(df):,} hourly records, {df['datetime'].min():%d %b %Y} to "
          f"{df['datetime'].max():%d %b %Y}")
    print(f"Registered users make {df['registered'].sum() / df['count'].sum():.1%} of rentals")

    # ---------------------------------------------------- Demand patterns
    hourly = df.groupby(df["datetime"].dt.hour)["count"].mean()
    monthly = df.groupby(df["datetime"].dt.month)["count"].mean()
    yearly = df.groupby(df["datetime"].dt.year)["count"].mean()
    print(f"Peak hour: {hourly.idxmax()}:00 ({hourly.max():.0f} rentals/hour on average); "
          f"quietest: {hourly.idxmin()}:00 ({hourly.min():.0f})")
    print(f"Feb -> Mar change: {monthly[3] / monthly[2] - 1:+.1%}")
    print(f"Busiest month: {monthly.idxmax()}, quietest: {monthly.idxmin()}")
    print(f"Average hourly demand {yearly.index[0]} -> {yearly.index[1]}: "
          f"{yearly.iloc[1] / yearly.iloc[0] - 1:+.1%}")

    # ------------------------------------------------------------- Tests
    two_group_test(df, "workingday", {1: "Working day", 0: "Weekend/holiday"})
    two_group_test(df, "holiday", {1: "Holiday", 0: "Non-holiday"})

    # Weather vs season: count how many hours fall in each combination.
    # Weather 4 (heavy rain) has a single record, so it is left out.
    table = pd.crosstab(df["season"].map(SEASONS), df.loc[df.weather < 4, "weather"].map(WEATHER))
    chi2, p_chi, dof, _ = stats.chi2_contingency(table)
    print(f"\nH0: weather is independent of season\n{table.to_string()}\n"
          f"    Chi-square = {chi2:.1f}, dof = {dof}, p = {p_chi:.2e} -> {verdict(p_chi)}")

    many_group_test(df[df.weather < 4], "weather", {k: WEATHER[k] for k in [1, 2, 3]})
    many_group_test(df, "season", SEASONS)

    # ------------------------------------------------------------- Charts
    fig, ax = plt.subplots(figsize=(8, 4))
    hourly.plot(ax=ax, color=TEAL, marker="o")
    ax.set(xlabel="Hour of day", ylabel="Average rentals per hour",
           title="Demand peaks at 8 am and 5-6 pm commute times")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMAGES / "hourly_demand.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df.groupby(df["season"].map(SEASONS), sort=False)["count"].mean().plot.bar(
        ax=axes[0], color=TEAL, rot=0)
    axes[0].set(title="Average hourly rentals by season", xlabel="", ylabel="Rentals per hour")
    df[df.weather < 4].groupby(df["weather"].map(WEATHER), sort=False)["count"].mean().plot.bar(
        ax=axes[1], color=LIGHT, rot=0)
    axes[1].set(title="Average hourly rentals by weather", xlabel="", ylabel="Rentals per hour")
    fig.tight_layout()
    fig.savefig(IMAGES / "season_weather.png", dpi=150)
    print(f"\nCharts saved to {IMAGES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
