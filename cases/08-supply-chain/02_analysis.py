"""Case 8, step 2: shortage build-up and release, bullwhip check, payment power, Monte Carlo.

Working script, not part of the website. Reads working_capital.csv from step 1.
Writes the four figures used on the case page and prints the numbers quoted there.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
wc = pd.read_csv(HERE / "working_capital.csv")
order = ["ABB", "Autoliv", "Ericsson", "Nokia", "Philips", "STMicro"]  # alphabetical
cur = wc.groupby("company")["currency"].first()

NAVY, OCHRE, GREY, LINE, SHADE = "#4A6D8C", "#B3402B", "#5B6573", "#E2E4E7", "#EEF0F2"  # second series, accent, secondary text, rules, shading
TEXT = "#14202E"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": LINE, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "savefig.dpi": 200,
                     "savefig.facecolor": "white"})


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def bn(x, c):
    return f"{c} {x / 1e9:.1f} bn"


# ---- 1. Build-up and release of inventory days -------------------------------
rows = []
for c in order:
    d = wc[wc.company == c].set_index("year")
    base = d.loc[2020, "dio"]
    peak_year = d.loc[2021:2023, "dio"].idxmax()
    last = d.index.max()
    day_cost = d.loc[last, "cos"] / 365          # one day of inventory, latest cost base
    rows.append(dict(company=c, cur=cur[c], dio_2020=base, peak_year=peak_year,
                     dio_peak=d.loc[peak_year, "dio"], last_year=last, dio_last=d.loc[last, "dio"],
                     build_days=d.loc[peak_year, "dio"] - base,
                     release_days=d.loc[peak_year, "dio"] - d.loc[last, "dio"],
                     one_day=day_cost,
                     ccc_2020=d.loc[2020, "ccc"], ccc_last=d.loc[last, "ccc"]))
shortage = pd.DataFrame(rows)
shortage["build_cash"] = shortage.build_days * shortage.one_day
shortage["release_cash"] = shortage.release_days * shortage.one_day
shortage["still_above_2020"] = shortage.dio_last - shortage.dio_2020
print("\nInventory days around the shortage (cash at latest cost of sales)")
for r in shortage.itertuples():
    print(f"{r.company:9} DIO 2020 {r.dio_2020:5.0f}  peak {r.peak_year} {r.dio_peak:5.0f}  "
          f"{r.last_year} {r.dio_last:5.0f}  build {r.build_days:+5.0f} d  release {r.release_days:+5.0f} d"
          f" = {bn(r.release_cash, r.cur)}  1 day = {r.cur} {r.one_day / 1e6:.0f} m  "
          f"CCC 2020 {r.ccc_2020:.0f} -> {r.ccc_last:.0f}")
shortage.round(2).to_csv(HERE / "shortage_summary.csv", index=False)

# ---- Fig. 1: CCC and DIO per company ----------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
for ax, c in zip(axes.flat, order):
    d = wc[wc.company == c]
    ax.axvspan(2020.5, 2022.5, color=SHADE, lw=0, zorder=0)
    ax.plot(d.year, d.ccc, color=NAVY, lw=1.6)
    ax.plot(d.year, d.dio, color=OCHRE, lw=1.0)
    c_end, i_end = d.ccc.iloc[-1], d.dio.iloc[-1]
    nudge = max(0, 9 - abs(c_end - i_end)) / 2          # keep the two end labels apart
    up = 1 if c_end >= i_end else -1
    ax.text(d.year.iloc[-1] + 0.25, c_end + up * nudge, f"{c_end:.0f}", color=NAVY, fontsize=8.5, va="center")
    ax.text(d.year.iloc[-1] + 0.25, i_end - up * nudge, f"{i_end:.0f}", color=OCHRE, fontsize=8.5, va="center")
    ax.set_title(f"{c}  ({cur[c]}, {'IFRS' if d.standard.iloc[0] == 'ifrs-full' else 'US GAAP'})",
                 fontsize=9.5, color=TEXT, loc="left")
    ax.set_xlim(2016.6, 2026.3)
    ax.set_xticks([2017, 2019, 2021, 2023, 2025])
    ax.set_ylim(0, 160)
    ax.grid(axis="y", color=LINE, lw=0.6)
    ax.tick_params(length=0, labelsize=8.5)
    clean(ax)
axes[0, 0].text(2020.6, 150, "2021–22", fontsize=8, color=GREY)
axes[0, 0].text(2017, 16, "cash conversion cycle", fontsize=8.5, color=NAVY)
axes[0, 0].text(2017, 3, "inventory days", fontsize=8.5, color=OCHRE)
axes[0, 0].set_ylabel("days")
axes[1, 0].set_ylabel("days")
fig.tight_layout()
fig.savefig(HERE / "fig1-ccc.png")
plt.close(fig)

# ---- 2. Bullwhip check -------------------------------------------------------
bw = []
for c in order:
    d = wc[wc.company == c].set_index("year").sort_index()
    g = d[["inv", "rev"]].pct_change().loc[2019:2024]
    bw.append(dict(company=c, n=g.inv.notna().sum(), sd_inv=g.inv.std() * 100, sd_rev=g.rev.std() * 100))
bw = pd.DataFrame(bw)
bw["ratio"] = bw.sd_inv / bw.sd_rev
print("\nBullwhip check: std dev of yearly % change, 2019-2024\n", bw.round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(5.6, 2.5))
y = np.arange(len(order))
for i, r in enumerate(bw.itertuples()):
    ax.plot([r.sd_rev, r.sd_inv], [i, i], color=LINE, lw=2, zorder=1)
    ax.text(max(r.sd_inv, r.sd_rev) + 1, i, f"×{r.ratio:.1f}", va="center", fontsize=7.5, color=GREY)
ax.scatter(bw.sd_rev, y, color=NAVY, s=22, zorder=2, label="Revenue")
ax.scatter(bw.sd_inv, y, color=OCHRE, s=22, zorder=2, label="Inventory")
ax.set_yticks(y, order)
ax.invert_yaxis()
ax.set_xlim(0, max(bw.sd_inv.max(), bw.sd_rev.max()) + 6)
ax.set_xlabel("standard deviation of yearly change, %")
ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
clean(ax)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "fig2-bullwhip.png")
plt.close(fig)

# ---- 3. Who finances whom: DSO vs DPO, 2019 -> latest -------------------------
pw = []
for c in order:
    d = wc[wc.company == c].set_index("year")
    last = d.index.max()
    pw.append(dict(company=c, last=last, dso_19=d.loc[2019, "dso"], dpo_19=d.loc[2019, "dpo"],
                   dso_l=d.loc[last, "dso"], dpo_l=d.loc[last, "dpo"]))
pw = pd.DataFrame(pw)
pw["gap_19"], pw["gap_l"] = pw.dpo_19 - pw.dso_19, pw.dpo_l - pw.dso_l
print("\nDPO minus DSO (positive = suppliers wait longer than customers)\n", pw.round(0).to_string(index=False))

LABEL_POS = {"Nokia": (1.5, 0.5, "left"), "Autoliv": (-1.5, 1.5, "right"), "ABB": (2, -2.5, "left"),
             "Ericsson": (-1.5, 1.2, "right"), "Philips": (-1.5, -3.5, "right"), "STMicro": (-1.5, 1.5, "right")}
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.plot([40, 110], [40, 110], color=LINE, lw=1, zorder=0)
ax.text(101, 104, "DPO = DSO", fontsize=7, color=GREY, rotation=40)
for r in pw.itertuples():
    ax.annotate("", xy=(r.dso_l, r.dpo_l), xytext=(r.dso_19, r.dpo_19),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1, mutation_scale=8))
    ax.scatter(r.dso_19, r.dpo_19, s=12, facecolor="white", edgecolor=NAVY, zorder=3)
    dx, dy, ha = LABEL_POS.get(r.company, (1.5, 1.5, "left"))
    ax.text(r.dso_l + dx, r.dpo_l + dy, r.company, fontsize=7.5, color=TEXT, ha=ha)
ax.text(42, 108, "suppliers finance\nthe company", fontsize=7, color=GREY, va="top")
ax.text(108, 42, "the company finances\nits customers", fontsize=7, color=GREY, ha="right")
ax.set_xlim(40, 110)
ax.set_ylim(40, 110)
ax.set_xlabel("days sales outstanding (customers)")
ax.set_ylabel("days payables outstanding (suppliers)")
ax.tick_params(length=0)
clean(ax)
fig.tight_layout()
fig.savefig(HERE / "fig3-power.png")
plt.close(fig)

# ---- 4. Monte Carlo: demand falls while purchases are committed ---------------
# Assumptions (kept simple on purpose):
#   - demand falls by d, triangular between 10% and 20%, most likely 15%
#   - purchases for one lead time L are already committed and cannot be cancelled
#   - L is triangular between 60 and 180 days, most likely 90 (long lead times as in 2021-22)
#   - everything committed arrives; the part not needed stays as inventory
#   => extra inventory = cost of sales per day x L x d, i.e. L x d extra inventory days
rng = np.random.default_rng(2026)
N = 10_000
d = rng.triangular(0.10, 0.15, 0.20, N)
L = rng.triangular(60, 90, 180, N)
extra_days = L * d
q = np.percentile(extra_days, [5, 50, 95])
print(f"\nMonte Carlo extra inventory days: P5 {q[0]:.1f}  P50 {q[1]:.1f}  P95 {q[2]:.1f}")
mc = shortage[["company", "cur", "one_day"]].copy()
for p, v in zip(["p5", "p50", "p95"], q):
    mc[p] = mc.one_day * v
for r in mc.itertuples():
    print(f"{r.company:9} {r.cur}  P50 {r.p50 / 1e9:.2f} bn  P95 {r.p95 / 1e9:.2f} bn")
mc.round(0).to_csv(HERE / "montecarlo_summary.csv", index=False)

fig, ax = plt.subplots(figsize=(5.6, 2.2))
ax.hist(extra_days, bins=60, color=NAVY)
for v, lab in zip(q, ["P5", "P50", "P95"]):
    ax.axvline(v, color=OCHRE, lw=1)
    ax.text(v + 0.3, ax.get_ylim()[1] * 0.92, f"{lab} {v:.0f} d", fontsize=7.5, color=OCHRE)
ax.set_xlabel("extra days of inventory after one lead time")
ax.set_yticks([])
ax.tick_params(length=0)
ax.spines["left"].set_visible(False)
clean(ax)
fig.tight_layout()
fig.savefig(HERE / "fig4-montecarlo.png")
plt.close(fig)
