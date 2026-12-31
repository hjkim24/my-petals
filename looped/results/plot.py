"""python plot.py summary.csv out.png FONT_REGULAR.ttf FONT_BOLD.ttf"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["max_ctx"] == "4096"]
reg, bold = (fm.FontProperties(fname=f) for f in sys.argv[3:5])
fm.fontManager.addfont(sys.argv[3])
plt.rcParams.update({"font.family": reg.get_name(), "font.size": 11, "axes.unicode_minus": False})
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {"1": ("#257de0", "o"), "2": ("#f47230", "s"), "4": ("#00b894", "^")}
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), width_ratios=[1.75, 1], layout="constrained")
for rep, (color, mark) in STYLE.items():
    pts = [(float(r["rtt_ms"]), float(r["token_ms"])) for r in rows if r["replication"] == rep]
    a.plot(*zip(*pts), color=color, marker=mark, lw=2, ms=8, mec="white", mew=1.5, label=f"가중치 {rep}배", clip_on=False, zorder=3)
    a.annotate(f"{rep}배  {pts[-1][1]:,.0f}ms", pts[-1], xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontproperties=bold)
a.set(xlim=(-1.5, 50), ylim=(0, 1300), xticks=[0, 2, 10, 20, 30, 40, 50], xlabel="노드 간 왕복 지연 (ms)")
a.set_title("토큰당 생성 시간 (ms)", loc="left", fontproperties=bold, fontsize=13, color=INK)
a.legend(frameon=False, loc="lower right")
mem = {r["replication"]: float(r["max_node_cuda_gib"]) for r in rows}
for i, (rep, (color, _)) in enumerate(STYLE.items()):
    b.bar(i, mem[rep], width=0.5, color=color, zorder=3)
    b.text(i, mem[rep] + 0.08, f"{mem[rep]:.2f}", ha="center", color=INK, fontproperties=bold)
b.set(xticks=range(3), xticklabels=[f"가중치 {r}배" for r in STYLE], ylim=(0, 5.5))
b.set_title("노드당 최대 GPU 메모리 (GiB)", loc="left", fontproperties=bold, fontsize=13, color=INK)
for ax in (a, b):
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, colors=SOFT)
    ax.xaxis.label.set_color(SOFT)
fig.get_layout_engine().set(rect=(0, 0, 0.99, 1))
fig.savefig(sys.argv[2], dpi=200, facecolor="white")
