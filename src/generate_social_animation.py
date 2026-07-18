"""
generate_social_animation.py

Branded, square (1080x1080) animation for LinkedIn/Instagram, built from the
project's real trained model and training table -- same navy/gold visual
identity as the static Instagram graphics.

Shows the core insight animated: as the IMO's required CII threshold
tightens every year through 2030, more of the fleet's (unchanged) attained
CII values fall into the D/E risk zone.

Run: python src/generate_social_animation.py
Requires: pip install matplotlib pandas numpy pillow
Optional (for MP4, recommended for LinkedIn/Instagram native video):
         ffmpeg must be installed and on PATH.

Output:
  outputs/charts/social_cii_animation.gif   - works everywhere, incl. LinkedIn comments
  outputs/charts/social_cii_animation.mp4   - best for LinkedIn feed post + Instagram Reels/feed
                                               (skipped automatically if ffmpeg isn't found)
"""
import glob
import os
import shutil

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter


def find_ffmpeg() -> str | None:
    """
    Looks for ffmpeg.exe in PATH first (works once a terminal has been
    restarted after install), then falls back to scanning the common
    winget install location directly -- this avoids relying on a PATH
    refresh that Windows terminals are notoriously inconsistent about.
    """
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    winget_glob = os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\ffmpeg-*\bin\ffmpeg.exe"
    )
    matches = glob.glob(winget_glob)
    if matches:
        return matches[0]

    return None

DATA_PATH = "data/cii_training_table.csv"
OUT_DIR = "outputs/charts"
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise SystemExit(
        "Missing data/cii_training_table.csv. Run the pipeline first:\n"
        "  python src/generate_sample_data.py\n"
        "  python src/build_cii_dataset.py"
    )

# =============================================================================
# Brand palette -- matches instagram_01_launch.png / instagram_02_insight.png
# =============================================================================
NAVY = "#0B2545"
NAVY_DARK = "#06142A"
STEEL = "#3A6EA5"
GOLD = "#C9A227"
OFFWHITE = "#E6ECF4"
RED = "#D73027"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": NAVY_DARK,
    "axes.facecolor": NAVY_DARK,
    "savefig.facecolor": NAVY_DARK,
    "text.color": OFFWHITE,
    "axes.labelcolor": OFFWHITE,
    "xtick.color": OFFWHITE,
    "ytick.color": OFFWHITE,
    "axes.edgecolor": "#3A5375",
})

df = pd.read_csv(DATA_PATH)

top_type = df["ship_type"].value_counts().idxmax()
subset = df[df["ship_type"] == top_type].copy()

# Reconstruct each year's required CII for this ship type from the one
# required_cii value we have on record (reporting year 2023), using the
# published IMO annual reduction factors relative to the 2019 baseline.
IMO_REDUCTION_VS_2019 = {
    2019: 0.00, 2020: 0.01, 2021: 0.02, 2022: 0.03, 2023: 0.05, 2024: 0.07,
    2025: 0.09, 2026: 0.11, 2027: 0.13, 2028: 0.15, 2029: 0.17, 2030: 0.19,
}
req_2023 = subset["required_cii_reporting_year"].iloc[0]
req_2019 = req_2023 / (1 - IMO_REDUCTION_VS_2019[2023])
required_by_year = {yr: req_2019 * (1 - f) for yr, f in IMO_REDUCTION_VS_2019.items()}

attained_values = subset["attained_cii"].values
years_anim = list(range(2019, 2031))
rng = np.random.default_rng(7)
x_jitter = rng.uniform(-0.16, 0.16, len(attained_values))

# =============================================================================
# Build the figure -- square, branded, title/CTA baked in so the file is
# self-contained and still communicates the point with sound off (most
# social video is watched muted).
# =============================================================================
fig, ax = plt.subplots(figsize=(9, 9))
fig.subplots_adjust(top=0.82, bottom=0.14, left=0.12, right=0.95)

fig.suptitle("Maritime CII Risk Predictor", fontsize=26, fontweight="bold", color="white", y=0.965)
fig.text(0.5, 0.905, "Required CII threshold tightens every year through 2030",
          ha="center", fontsize=14, color=OFFWHITE)

ax.set_xlim(2018.4, 2030.6)
y_max = max(attained_values.max(), max(required_by_year.values())) * 1.18
ax.set_ylim(0, y_max)
ax.set_xlabel("Year", fontsize=13)
ax.set_ylabel("CII (gCO2 / transport work)", fontsize=13)
ax.grid(alpha=0.15, color=OFFWHITE)
for spine in ax.spines.values():
    spine.set_color("#3A5375")

line, = ax.plot([], [], color=GOLD, linewidth=3.5, label="Required CII threshold")
scatter = ax.scatter([], [], s=26, color=STEEL, alpha=0.65,
                      label=f"{top_type.replace('_', ' ').title()} fleet (n={len(subset)})")
risk_fill = None
year_badge = ax.text(0.03, 0.93, "", transform=ax.transAxes, fontsize=22, fontweight="bold",
                      color="white", bbox=dict(boxstyle="round,pad=0.4", facecolor=NAVY, edgecolor=GOLD, linewidth=1.5))
risk_text = ax.text(0.97, 0.93, "", transform=ax.transAxes, fontsize=15, fontweight="bold",
                     color=RED, ha="right")
legend = ax.legend(loc="lower left", framealpha=0.15, labelcolor=OFFWHITE, fontsize=11)

fig.text(0.5, 0.045, "github.com/AshrafMasoud0/maritime-cii-predictor",
          ha="center", fontsize=13, color=GOLD, fontweight="bold")

HOLD_FRAMES = 8  # extra still frames at the end so the final message is readable


def total_frames():
    return len(years_anim) + HOLD_FRAMES


def init():
    line.set_data([], [])
    scatter.set_offsets(np.empty((0, 2)))
    year_badge.set_text("")
    risk_text.set_text("")
    return line, scatter, year_badge, risk_text


def animate(frame):
    idx = min(frame, len(years_anim) - 1)
    current_years = years_anim[:idx + 1]
    current_reqs = [required_by_year[y] for y in current_years]
    line.set_data(current_years, current_reqs)

    this_year = years_anim[idx]
    x_scatter = np.full(len(attained_values), this_year, dtype=float) + x_jitter
    scatter.set_offsets(np.column_stack([x_scatter, attained_values]))

    at_risk = int((attained_values > required_by_year[this_year]).sum())
    pct = at_risk / len(attained_values)

    year_badge.set_text(f"  {this_year}  ")
    if frame >= len(years_anim) - 1:
        risk_text.set_text(f"{pct:.0%} of fleet now above threshold")
    else:
        risk_text.set_text(f"{pct:.0%} above threshold")

    return line, scatter, year_badge, risk_text


anim = FuncAnimation(fig, animate, init_func=init, frames=total_frames(), interval=550, blit=True)

gif_path = os.path.join(OUT_DIR, "social_cii_animation.gif")
anim.save(gif_path, writer=PillowWriter(fps=2))
print(f"saved {gif_path}")

ffmpeg_path = find_ffmpeg()
if ffmpeg_path:
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg_path
    mp4_path = os.path.join(OUT_DIR, "social_cii_animation.mp4")
    anim.save(mp4_path, writer=FFMpegWriter(fps=2, bitrate=3000))
    print(f"saved {mp4_path} (using ffmpeg at {ffmpeg_path})")
else:
    print("ffmpeg not found on PATH or in the common winget install location -- skipped "
          "MP4 export. Install ffmpeg (https://ffmpeg.org/download.html) and re-run this "
          "script to also get an .mp4, which LinkedIn/Instagram handle better than GIF "
          "for native feed posts.")

plt.close(fig)
