import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # draw straight to PNG files, no window
import matplotlib.pyplot as plt
import pandas as pd

from src.db import get_connection
from src.train import METRICS_PATH

FIGURES = Path("reports/figures")
COUNTRY = {"Europe/London": "UK", "Europe/Stockholm": "Sweden", "Europe/Oslo": "Norway",
           "Europe/Madrid": "Spain", "Atlantic/Canary": "Spain", "Africa/Algiers": "Algeria"}
COLOURS = {"UK": "#257de0", "Sweden": "#f47230", "Norway": "#00b894", "Spain": "#f2a600",
           "Algeria": "#ee7fac"}
FORMULA, MODEL = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
NICE_NAMES = {
    "fc_cloud_low": "Low cloud", "fc_cloud_mid": "Mid cloud", "fc_cloud_high": "High cloud",
    "fc_humidity": "Humidity", "fc_visibility_m": "Visibility", "fc_wind_kmh": "Wind",
    "fc_dew_spread_c": "Temperature minus dew point", "fc_pressure_hpa": "Air pressure",
    "moon_illumination": "Moon lit", "moon_fraction_up": "Moon up", "bortle": "Bortle",
    "sun_min_alt": "Sun's lowest point", "latitude": "Latitude", "longitude": "Longitude",
    "month": "Month",
}


def new_chart(title, subtitle, height=6):
    """An empty chart with the title and subtitle on top and quiet axes."""
    fig, ax = plt.subplots(figsize=(9, height), dpi=150)
    fig.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=14, color=INK, fontweight="bold")
    fig.text(0.02, 0.925, subtitle, ha="left", va="top", fontsize=10, color=INK_2, wrap=True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, labelsize=10, length=0)
    return fig, ax


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, facecolor="white")
    plt.close(fig)
    print(f"Saved {FIGURES / name}")


def error_by_place(metrics):
    errors = pd.DataFrame(metrics["test_mae_by_place"]).T.sort_values("formula")
    better = (errors["model"] < errors["formula"]).sum()
    fig, ax = new_chart(f"The model cuts the error at {better} of the 15 places",
                        f"Average error in score points on {metrics['test_nights']:,} test nights "
                        "(June to November 2026). Lower is better.", height=7)
    rows = range(len(errors))
    ax.hlines(rows, errors[["formula", "model"]].min(axis=1), errors[["formula", "model"]].max(axis=1),
              color="#c2c2c2", linewidth=2, zorder=1)
    ax.scatter(errors["formula"], rows, s=70, color=FORMULA, edgecolor="white", linewidth=2,
               zorder=2, label="Formula on the forecast")
    ax.scatter(errors["model"], rows, s=70, color=MODEL, edgecolor="white", linewidth=2,
               zorder=3, label="Model")
    ax.set_yticks(list(rows), errors.index, color=INK)
    ax.set_xlim(0, None)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=10)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.86, bottom=0.07)
    save(fig, "error_by_place.png")


def score_by_month(conn):
    nights = pd.read_sql("SELECT f.night_date, f.true_score, l.timezone FROM nightly_features AS f "
                         "JOIN locations AS l ON l.location_id = f.location_id", conn)
    nights["country"] = nights["timezone"].map(COUNTRY)
    nights["month"] = pd.to_datetime(nights["night_date"]).dt.month
    monthly = nights.groupby(["month", "country"])["true_score"].mean().unstack()
    fig, ax = new_chart("Norway and Sweden lose their summer nights to twilight",
                        "Average true sky score per month, 2024 to 2026, three places per country.")
    for country, colour in COLOURS.items():
        ax.plot(monthly.index, monthly[country], color=colour, linewidth=2,
                solid_capstyle="round", solid_joinstyle="round")
        ax.scatter(12, monthly.loc[12, country], s=50, color=colour, edgecolor="white",
                   linewidth=2, zorder=3)
        ax.annotate(f"{country} {monthly.loc[12, country]:.1f}", (12, monthly.loc[12, country]),
                    xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
                                 "Oct", "Nov", "Dec"])
    ax.set_ylim(0, None)
    ax.set_xlim(0.7, 13.6)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.legend([plt.Line2D([], [], color=c, linewidth=2) for c in COLOURS.values()], COLOURS.keys(),
              loc="upper center", ncols=5, frameon=False, labelcolor=INK, fontsize=10,
              bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.07)
    save(fig, "score_by_month.png")


def feature_importance(metrics):
    importance = pd.Series(metrics["importance"]).drop("baseline_score").sort_values()
    fig, ax = new_chart("After the formula itself, where the place is helps the model most",
                        "How much the test error grows when each input is shuffled. The formula's own "
                        f"score ({metrics['importance']['baseline_score']:.2f}) is left out so the "
                        "rest can be seen.")
    ax.barh([NICE_NAMES[name] for name in importance.index], importance, height=0.55, color=FORMULA)
    ax.tick_params(axis="y", colors=INK)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.84, bottom=0.07)
    save(fig, "feature_importance.png")


if __name__ == "__main__":
    metrics = json.loads(Path(METRICS_PATH).read_text())
    error_by_place(metrics)
    score_by_month(get_connection())
    feature_importance(metrics)
