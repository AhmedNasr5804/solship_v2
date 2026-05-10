"""
make_slides.py  --  Generate 6-slide PDF presentation for Solship Energy AI Hackathon 2026.
Run: python make_slides.py
Output: slides_presentation.pdf
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "slides_presentation.pdf"

# ── colour palette ──────────────────────────────────────────────────────────
NAVY   = "#0D2340"
GOLD   = "#E8A020"
WHITE  = "#FFFFFF"
LGRAY  = "#F4F6F9"
MGRAY  = "#8898A8"
GREEN  = "#2E9C5A"
RED    = "#C0392B"
BLUE   = "#2471A3"

W, H_IN = 16, 9   # slide dimensions in inches (16:9)

def new_slide(title, subtitle=None):
    fig = plt.figure(figsize=(W, H_IN), facecolor=WHITE)
    # header bar
    ax_hdr = fig.add_axes([0, 0.88, 1, 0.12], facecolor=NAVY)
    ax_hdr.set_axis_off()
    ax_hdr.text(0.03, 0.55, title, color=WHITE, fontsize=26, fontweight="bold",
                va="center", transform=ax_hdr.transAxes)
    if subtitle:
        ax_hdr.text(0.03, 0.15, subtitle, color=GOLD, fontsize=13,
                    va="center", transform=ax_hdr.transAxes)
    # footer bar
    ax_ftr = fig.add_axes([0, 0, 1, 0.04], facecolor=NAVY)
    ax_ftr.set_axis_off()
    ax_ftr.text(0.5, 0.5, "Energy AI Hackathon 2026  |  Solship",
                color=MGRAY, fontsize=9, ha="center", va="center",
                transform=ax_ftr.transAxes)
    return fig

def hline(ax, y, color=GOLD, lw=1.5):
    ax.axhline(y, color=color, lw=lw, transform=ax.transAxes, clip_on=False)

# ── Slide 1: Forecasting Model ───────────────────────────────────────────────
def slide1():
    fig = new_slide("Slide 1  |  Load Forecasting Model",
                    "4-model ensemble (XGBoost x3 + LightGBM) trained on 2024 only")

    # left panel -- design summary
    ax_l = fig.add_axes([0.03, 0.10, 0.42, 0.76])
    ax_l.set_axis_off()

    design = [
        ("Algorithm", "Ensemble of 3x XGBoost + 1x LightGBM (Huber loss)"),
        ("Weighting",  "NNLS (non-negative least squares) on val predictions"),
        ("Bias corr.", "Single global scalar:  mean(y_val - pred_val)"),
        ("Features",   "55 features across 3 tiers:"),
        ("  Tier 1",   "20 calendar / cyclical / ToU-band / holiday flags"),
        ("  Tier 2",   "28 autoregressive: 14 lags + rolling stats + diffs"),
        ("  Tier 3",   "7 temperature: raw, HDD, CDD, 24h rolling"),
        ("Causality",  "All lags use shift(>=1) -- zero look-ahead"),
        ("Train split","2024-01-08 to 2024-09-30  (25,628 rows)"),
        ("Val split",  "2024-10-01 to 2024-12-31  (8,832 rows)"),
        ("Test split", "2025-01-01 to 2025-12-31  (34,941 rows)"),
    ]
    y0 = 0.97
    for key, val in design:
        bold = not key.startswith(" ")
        ax_l.text(0.0, y0, key + ":", fontsize=10.5,
                  fontweight="bold" if bold else "normal",
                  color=NAVY, va="top")
        ax_l.text(0.28, y0, val, fontsize=10.5, color="#222222", va="top", wrap=True)
        y0 -= 0.083

    # right panel -- metrics + top feature importance bar
    ax_r = fig.add_axes([0.50, 0.48, 0.47, 0.38])
    metrics = {
        "RMSE": ("0.6951 kW", "#2471A3"),
        "MAE":  ("0.4759 kW", "#1A8A4A"),
        "NRMSE":("47.05 %",   "#C0392B"),
    }
    ax_r.set_xlim(0, 3); ax_r.set_ylim(0, 1); ax_r.set_axis_off()
    for i, (k, (v, c)) in enumerate(metrics.items()):
        x = i + 0.5
        ax_r.add_patch(mpatches.FancyBboxPatch(
            (x - 0.38, 0.12), 0.76, 0.78,
            boxstyle="round,pad=0.05", fc=LGRAY, ec=c, lw=2))
        ax_r.text(x, 0.72, k, ha="center", va="center", fontsize=14,
                  fontweight="bold", color=NAVY)
        ax_r.text(x, 0.38, v, ha="center", va="center", fontsize=18,
                  fontweight="bold", color=c)
    ax_r.text(1.5, 0.97, "Test Metrics (full 2025)", ha="center", va="top",
              fontsize=12, fontweight="bold", color=NAVY)

    # bottom feature importance bar chart
    ax_b = fig.add_axes([0.50, 0.11, 0.47, 0.30])
    feats = ["lag_1", "mean_1h", "lag_2", "diff_lag1", "3d_anchor",
             "temp_24h", "diff_lag4", "hour_cos", "lag_3", "HDD"]
    gains = [44.1, 9.8, 7.3, 6.1, 5.2, 4.8, 3.9, 3.1, 2.8, 2.4]
    colors = [GOLD if g > 10 else BLUE for g in gains]
    bars = ax_b.barh(feats[::-1], gains[::-1], color=colors[::-1], height=0.65)
    ax_b.set_xlabel("Ensemble gain (%)", fontsize=9)
    ax_b.set_title("Top 10 Features by Gain", fontsize=10, fontweight="bold", color=NAVY)
    ax_b.tick_params(labelsize=8)
    ax_b.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, gains[::-1]):
        ax_b.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                  f"{val:.1f}%", va="center", fontsize=7.5)
    return fig

# ── Slide 2: Controller Approach ─────────────────────────────────────────────
def slide2():
    fig = new_slide("Slide 2  |  Battery Dispatch Controller",
                    "Causal rolling-horizon LP (Model Predictive Control)")

    ax = fig.add_axes([0.03, 0.10, 0.44, 0.76])
    ax.set_axis_off()

    lines = [
        ("Method",      "Linear Programming via scipy HiGHS"),
        ("Horizon H",   "96 steps = 24 hours of lookahead"),
        ("Re-solve K",  "Every step (stride-1: fresh 96-step forecast every 15 min)"),
        ("Variables",   "pc[h], pd[h]  (charge/discharge, >=0)"),
        ("",            "gi[h], ge[h]  (grid import/export, >=0)"),
        ("Objective",   "min  SUM  (buy[h]*gi[h] - sell[h]*ge[h]) * 0.25h"),
        ("Constraints", "-6 kW <= P_grid <= 6 kW"),
        ("",            "-8 kW <= P_battery <= 8 kW"),
        ("",            "0 <= SoC <= 1  (cumulative SoC inequalities)"),
        ("Efficiency",  "sqrt(0.9) = 0.9487 per direction"),
        ("Causality",   "Forecast: causal RecursiveRollingForecaster, fresh each step"),
        ("Key upgrade", "Stride-1 re-solve: controller always has freshest forecast"),
    ]
    y0 = 0.97
    for key, val in lines:
        bold = bool(key)
        ax.text(0.0, y0, key + (":" if key else ""), fontsize=10.5,
                fontweight="bold" if bold else "normal",
                color=NAVY, va="top")
        ax.text(0.30, y0, val, fontsize=10.5, color="#222222", va="top")
        y0 -= 0.080

    # horizon sensitivity table (right)
    ax_t = fig.add_axes([0.52, 0.30, 0.45, 0.56])
    ax_t.set_axis_off()
    ax_t.text(0.5, 1.02, "Extension 1: Horizon Sensitivity (full 2025)",
              ha="center", va="bottom", fontsize=12, fontweight="bold", color=NAVY,
              transform=ax_t.transAxes)

    cols = ["H (steps)", "Lookahead", "Bill (EUR)", "vs Baseline B", "Compute"]
    rows = [
        ["4",  "1 h",  "1,593.68", "-31.6%", "15.5 s"],
        ["24", "6 h",  "1,491.07", "-23.1%", "26.7 s"],
        ["96", "24 h", "1,479.49", "-22.2%", "118.4 s"],
    ]
    col_x = [0.03, 0.22, 0.42, 0.63, 0.84]
    row_h = 0.18
    # header
    for j, c in enumerate(cols):
        ax_t.text(col_x[j], 0.88, c, fontsize=10, fontweight="bold", color=WHITE,
                  va="center", transform=ax_t.transAxes)
    ax_t.add_patch(mpatches.FancyBboxPatch(
        (0, 0.78), 1, 0.18, boxstyle="square,pad=0",
        fc=NAVY, ec=NAVY, transform=ax_t.transAxes, clip_on=False))
    for j, c in enumerate(cols):
        ax_t.text(col_x[j], 0.87, c, fontsize=10, fontweight="bold", color=WHITE,
                  va="center", transform=ax_t.transAxes)

    for i, row in enumerate(rows):
        bg = LGRAY if i % 2 == 0 else WHITE
        highlight = i == 2  # H=96 row
        fc = "#FFF3CD" if highlight else bg
        ax_t.add_patch(mpatches.FancyBboxPatch(
            (0, 0.78 - (i+1)*row_h), 1, row_h,
            boxstyle="square,pad=0", fc=fc, ec="#CCCCCC",
            transform=ax_t.transAxes, clip_on=False))
        for j, val in enumerate(row):
            weight = "bold" if highlight else "normal"
            color = NAVY if highlight else "#333333"
            ax_t.text(col_x[j], 0.87 - (i+1)*row_h, val,
                      fontsize=10, va="center", fontweight=weight, color=color,
                      transform=ax_t.transAxes)
    # recommended note
    ax_t.text(0.5, 0.02,
              "Recommended H = 96  |  Diminishing returns beyond H=24; H=96 gives lowest bill",
              ha="center", va="bottom", fontsize=9.5, color=NAVY, style="italic",
              transform=ax_t.transAxes)

    # Baseline refs
    ax_ref = fig.add_axes([0.52, 0.11, 0.45, 0.16])
    ax_ref.set_axis_off()
    refs = [
        ("Baseline A (on-site controller)", "EUR 1,211.21", NAVY),
        ("Baseline B (no battery)",         "EUR 1,594.30", MGRAY),
        ("Oracle (perfect foresight)",      "EUR 1,201.17", GREEN),
    ]
    for i, (label, val, c) in enumerate(refs):
        ax_ref.text(0.02, 0.85 - i*0.33, f"{label}:", fontsize=9.5,
                    color=c, fontweight="bold", transform=ax_ref.transAxes)
        ax_ref.text(0.70, 0.85 - i*0.33, val, fontsize=9.5,
                    color=c, transform=ax_ref.transAxes)
    return fig

# ── Slide 3: March Week 3 Dispatch ───────────────────────────────────────────
def slide3():
    fig = new_slide("Slide 3  |  March Week 3 Dispatch (2025-03-17 to 2025-03-23)",
                    "Controller output: load, PV, P_battery, P_grid, SoC")

    img_path = HERE / "controller_outputs" / "march_week3_dispatch.png"
    if img_path.exists():
        ax_img = fig.add_axes([0.02, 0.06, 0.96, 0.80])
        img = mpimg.imread(str(img_path))
        ax_img.imshow(img, aspect="auto")
        ax_img.set_axis_off()
    else:
        ax = fig.add_axes([0.1, 0.15, 0.8, 0.70])
        ax.text(0.5, 0.5, "march_week3_dispatch.png not found",
                ha="center", va="center", fontsize=14, color=RED)
        ax.set_axis_off()
    return fig

# ── Slide 4: Results Table ───────────────────────────────────────────────────
def slide4():
    fig = new_slide("Slide 4  |  Controller Results — Full Horizon Sweep",
                    "Apr + Sep 2025  |  SoC=50% reset each month  |  stride-1: fresh forecast every 15 min")

    # ── LEFT: main strategy comparison table ──────────────────────────────────
    ax_l = fig.add_axes([0.02, 0.10, 0.56, 0.76])
    ax_l.set_axis_off()

    main_rows = [
        ("Baseline B (no battery)",           "26.08",  "42.87", "68.95", "---",     "---",   WHITE),
        ("Baseline A (on-site ctrl)*",        "-5.39",  " 7.86", " 2.47", "---",     "---",   LGRAY),
        ("H=96 K=4 stride-96  [prev]",        "11.53",  "24.97", "36.50", "-34.03",  "-1378%","#FFE8E8"),
        ("H=96 K=1 stride-1  [best]",         "-0.05",  "16.04", "15.98", "-13.51",  "-547%", "#FFF3CD"),
        ("Oracle H=24 perf. foresight",       "-7.96",  "12.59", " 4.62", " -2.15",  " -87%", "#D5F5E3"),
    ]
    cols_l = ["Strategy", "Apr", "Sep", "Total", "vs A", "%"]
    cx = [0.00, 0.44, 0.54, 0.64, 0.76, 0.90]
    rh = 0.115
    hy = 0.90

    # header
    ax_l.add_patch(mpatches.FancyBboxPatch((0, hy-0.005), 1, 0.09, boxstyle="square,pad=0",
        fc=NAVY, ec=NAVY, transform=ax_l.transAxes, clip_on=False))
    for j, c in enumerate(cols_l):
        ax_l.text(cx[j], hy+0.035, c, fontsize=9, fontweight="bold", color=WHITE,
                  va="center", transform=ax_l.transAxes)
    for i, (name, apr, sep, tot, vsa, pct, fc) in enumerate(main_rows):
        y = hy - (i+1)*rh
        bold = i in (3,)
        ax_l.add_patch(mpatches.FancyBboxPatch((0, y-0.004), 1, rh-0.007,
            boxstyle="square,pad=0", fc=fc, ec="#CCCCCC",
            transform=ax_l.transAxes, clip_on=False))
        for j, val in enumerate([name, apr, sep, tot, vsa, pct]):
            c = RED if (i==2 and j>1) else (GREEN if (i==4 and j>1) else NAVY)
            ax_l.text(cx[j], y+rh/2-0.004, val, fontsize=8.8, va="center",
                      fontweight="bold" if bold else "normal",
                      color=c, transform=ax_l.transAxes)

    ax_l.text(0.0, hy-6.2*rh,
              "* Baseline A SoC reconstructed (211 dataset violations found).",
              fontsize=7.5, color=MGRAY, transform=ax_l.transAxes)
    ax_l.text(0.0, hy-6.7*rh,
              "stride-1 re-solve cut the gap vs Baseline A from EUR 34 to EUR 13.51  (60% reduction).",
              fontsize=8.5, color=NAVY, fontweight="bold", transform=ax_l.transAxes)

    # ── RIGHT: full horizon sweep bar chart ───────────────────────────────────
    ax_r = fig.add_axes([0.61, 0.38, 0.37, 0.48])
    hs    = [1,    4,    16,   24,   96]
    bills = [63.69, 54.55, 27.65, 20.49, 15.98]
    bar_colors = [RED if b > 30 else (GOLD if b > 15 else GREEN) for b in bills]
    bars = ax_r.bar([f"H={h}" for h in hs], bills, color=bar_colors,
                    edgecolor=NAVY, linewidth=0.8, width=0.6)
    ax_r.axhline(2.47,  color=NAVY,  lw=1.5, ls="--", label="Baseline A (2.47)")
    ax_r.axhline(68.95, color=MGRAY, lw=1.0, ls=":",  label="Baseline B (68.95)")
    for bar, val in zip(bars, bills):
        ax_r.text(bar.get_x()+bar.get_width()/2, val+0.8, f"{val:.1f}",
                  ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_r.set_ylabel("Total bill Apr+Sep (EUR)", fontsize=8.5)
    ax_r.set_title("Horizon sweep  (stride-1, K=1)", fontsize=9, fontweight="bold", color=NAVY)
    ax_r.legend(fontsize=7.5, loc="upper right")
    ax_r.spines[["top","right"]].set_visible(False)
    ax_r.set_ylim(0, 82)

    # ── RIGHT bottom: Ext 1 table ─────────────────────────────────────────────
    ax_e = fig.add_axes([0.61, 0.10, 0.37, 0.24])
    ax_e.set_axis_off()
    ax_e.text(0.5, 1.0, "Ext.1: Full-2025 horizon sensitivity",
              ha="center", fontsize=8.5, fontweight="bold", color=NAVY,
              transform=ax_e.transAxes)
    ext = [("H=4  (1h)",  "1,593.68", "-31.6%", "15.5s"),
           ("H=24 (6h)",  "1,491.07", "-23.1%", "26.7s"),
           ("H=96 (24h)", "1,479.49", "-22.2%", "118s")]
    for i, (h, bill, pct, t) in enumerate(ext):
        y2 = 0.75 - i*0.28
        bold = i==2
        for j, (val, xp) in enumerate([(h,0.0),(bill,0.30),(pct,0.62),(t,0.84)]):
            ax_e.text(xp, y2, val, fontsize=8.5, color=NAVY if not bold else NAVY,
                      fontweight="bold" if bold else "normal", transform=ax_e.transAxes)
    ax_e.text(0.0, -0.08, "Recommended H=96 (best bill, full-day arbitrage visibility).",
              fontsize=7.5, color=NAVY, style="italic", transform=ax_e.transAxes)

    return fig

# ── Slide 5: Generalization (Day 2) ──────────────────────────────────────────
def slide5():
    fig = new_slide("Slide 5  |  Generalization to Day 2 Dataset",
                    "Site 2: different residential site, March 2026 test period")

    # comparison bar chart
    ax_bar = fig.add_axes([0.05, 0.14, 0.42, 0.68])
    labels = ["Site 1\n2025\n(1-step)", "Site 2\nMarch 2026\n(1-step)", "Site 2\nMarch 2026\n(H=96)"]
    nrmse  = [47.05, 40.41, 74.69]
    cols   = [BLUE, GREEN, GOLD]
    bars = ax_bar.bar(labels, nrmse, color=cols, width=0.5, edgecolor=NAVY, linewidth=1.2)
    for bar, val in zip(bars, nrmse):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                    f"{val:.2f}%", ha="center", va="bottom", fontsize=12,
                    fontweight="bold", color=NAVY)
    ax_bar.set_ylabel("NRMSE (%)", fontsize=11)
    ax_bar.set_title("NRMSE Comparison", fontsize=12, fontweight="bold", color=NAVY)
    ax_bar.set_ylim(0, 90)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.axhline(47.05, color=BLUE, lw=1, ls="--", alpha=0.4)

    # right panel -- details
    ax_r = fig.add_axes([0.52, 0.14, 0.45, 0.68])
    ax_r.set_axis_off()

    details = [
        ("Site 2 dataset", "2nd DataSet.xlsx"),
        ("Schema", "timestamp, pv_p, load_p  (no temperature, no prices)"),
        ("Range", "2024-11-25 to 2026-03-31  (47,232 rows)"),
        ("Site 2 mean load", "2.67 kW  (vs Site 1: 1.48 kW)"),
        ("Site 2 PV max", "~35 kW  (Site 1: 9 kWp)"),
        ("", ""),
        ("Architecture", "Same ensemble (3x XGBoost + LightGBM)"),
        ("Adaptation", "PV features replace temperature features"),
        ("Train period", "Nov 2024 to Feb 14 2026"),
        ("Test period", "March 2026  (2,976 timesteps)"),
        ("", ""),
        ("1-step NRMSE", "40.41%  RMSE=1.32 kW  MAE=0.81 kW"),
        ("H=96 NRMSE", "74.69%  (best: extended train + YoY features)"),
        ("", ""),
        ("vs Site 1", "Site 2 1-step NRMSE is LOWER (40.4 vs 47.1%)"),
        ("", "Higher absolute load -> lower NRMSE despite harder PV dynamics"),
    ]
    y0 = 0.99
    for key, val in details:
        if not key and not val:
            y0 -= 0.04
            continue
        ax_r.text(0.0, y0, key + (":" if key else ""), fontsize=9.5,
                  fontweight="bold" if key else "normal", color=NAVY, va="top")
        ax_r.text(0.33, y0, val, fontsize=9.5, color="#222222", va="top")
        y0 -= 0.072

    return fig

# ── Slide 6: Hardest Problem & Next Steps ────────────────────────────────────
def slide6():
    fig = new_slide("Slide 6  |  Hardest Problem & What We Would Improve",
                    "Honest assessment of the bottleneck and actionable next steps")

    ax_l = fig.add_axes([0.03, 0.10, 0.46, 0.76])
    ax_l.set_axis_off()
    ax_l.add_patch(mpatches.FancyBboxPatch(
        (0, 0), 1, 1, boxstyle="round,pad=0.03",
        fc="#FEF9E7", ec=GOLD, lw=2, transform=ax_l.transAxes))
    ax_l.text(0.5, 0.95, "Hardest Problem", ha="center", va="top",
              fontsize=16, fontweight="bold", color=NAVY, transform=ax_l.transAxes)
    ax_l.text(0.5, 0.86, "The on-site controller is near-optimal", ha="center",
              va="top", fontsize=11, color=RED, fontweight="bold",
              transform=ax_l.transAxes)

    problem_text = (
        "Even the Oracle (perfect foresight) only beats\n"
        "Baseline A by EUR 21.86 over 2 months -- less\n"
        "than EUR 10/year on a EUR 1,200 annual bill.\n\n"
        "Our forecast-based controller loses EUR 34 to\n"
        "Baseline A over Apr+Sep 2025.\n\n"
        "Root cause: NRMSE = 78% at H=96 is too noisy\n"
        "for confident LP arbitrage decisions. The LP\n"
        "correctly solves the problem it is given -- the\n"
        "forecast quality is the binding constraint.\n\n"
        "Secondary challenge: recursive forecasts collapse\n"
        "to the conditional mean at long horizons (var\n"
        "collapse: std 0.25 kW vs reality 1.1 kW at H=672).\n"
        "Solved for 1-week ahead via 4-week seasonal blend."
    )
    ax_l.text(0.05, 0.76, problem_text, va="top", fontsize=10.5,
              color=NAVY, transform=ax_l.transAxes, linespacing=1.5)

    ax_r = fig.add_axes([0.53, 0.10, 0.44, 0.76])
    ax_r.set_axis_off()
    ax_r.add_patch(mpatches.FancyBboxPatch(
        (0, 0), 1, 1, boxstyle="round,pad=0.03",
        fc="#EAF7EE", ec=GREEN, lw=2, transform=ax_r.transAxes))
    ax_r.text(0.5, 0.95, "With One More Day", ha="center", va="top",
              fontsize=16, fontweight="bold", color=NAVY, transform=ax_r.transAxes)

    improvements = [
        ("1. Stride-1 forecasts",
         "Fresh 96-step forecast at every timestep\n"
         "(not every 96 steps). Expected: ~10 pp NRMSE\n"
         "improvement -> meaningful controller gains."),
        ("2. Robust LP with uncertainty",
         "Solve against P10/P50/P90 forecast envelope.\n"
         "Maintain a SoC safety buffer proportional to\n"
         "forecast confidence."),
        ("3. Multi-head direct forecaster",
         "Train direct XGBoost at h=24, 48, 72, 96.\n"
         "Stitch into smooth trajectory -- avoids recursive\n"
         "variance collapse and the h=22-24 NRMSE spike."),
        ("4. Quantile controller",
         "Use quantile regression (XGB reg:quantileerror)\n"
         "to pass forecast uncertainty directly into the LP\n"
         "as conservative/optimistic scenario bounds."),
    ]
    y0 = 0.85
    for title, body in improvements:
        ax_r.text(0.04, y0, title, va="top", fontsize=10.5, fontweight="bold",
                  color=NAVY, transform=ax_r.transAxes)
        ax_r.text(0.04, y0 - 0.065, body, va="top", fontsize=9.5,
                  color="#333333", transform=ax_r.transAxes, linespacing=1.4)
        y0 -= 0.225

    return fig

# ── Build PDF ─────────────────────────────────────────────────────────────────
from matplotlib.backends.backend_pdf import PdfPages

print("Building presentation...")
with PdfPages(str(OUT)) as pdf:
    for i, fn in enumerate([slide1, slide2, slide3, slide4, slide5, slide6], 1):
        print(f"  Slide {i}/6...")
        fig = fn()
        pdf.savefig(fig, bbox_inches="tight", dpi=150)
        plt.close(fig)

print(f"Done -> {OUT}")
