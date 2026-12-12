"""Figure 2: loads data/curves.npz and data/curves_zoom.npz only (no computation)."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
H = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(H, 'data', 'curves.npz'), allow_pickle=True)
Z = np.load(os.path.join(H, 'data', 'curves_zoom.npz'))
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.6})
C = {"k": "#000000", "b": "#0072B2", "v": "#D55E00", "g": "#009E73"}
YMIN = 2e-3; ts = D['ts']
CUR = [(0, C["k"], "-", 1.6, r"$\mathrm{TER}$"),
       (3, C["b"], "--", 1.4, r"$\mathrm{TSR}$, bases $\{Z,F\}$"),
       (1, C["v"], "-.", 1.4, r"$\mathrm{TSR}$, CGLMP bases"),
       (2, C["g"], ":", 1.9, r"$\mathrm{TNR}$, CGLMP bases")]
ZOOM = (0.28, 0.44, 0.0, 0.065)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.5)); ax = axs.ravel()
for a, key, tit, lab in zip(ax[:3], ('amp', 'phase', 'depol'), ('amplitude damping', 'phase damping', 'depolarizing'), 'abc'):
    r = D['res_' + key]
    for col, c, ls, lw, label in CUR:
        y = np.where(r[:, col] > 1e-6, r[:, col], np.nan)
        dead = np.where(~(r[:, col] > 1e-6))[0]
        if len(dead):                      # the quantity vanishes: drop the line to the bottom at the first zero
            i = dead[0]; y = y.copy(); y[i] = YMIN * 0.5; y[i + 1:] = np.nan
            a.plot([ts[i]], [YMIN], marker="v", ms=4.5, color=c, clip_on=False, zorder=5, mec="w", mew=0.4)
        a.plot(ts, y, color=c, ls=ls, lw=lw, label=label)
    a.set_yscale("log"); a.set_ylim(YMIN, 1.6); a.set_xlim(0, 2)
    a.text(0.96, 0.94, r"(%s) %s" % (lab, tit), transform=a.transAxes, ha="right", va="top")
    a.grid(True, which="major", lw=0.3, color="0.85"); a.set_axisbelow(True)
ax[2].add_patch(Rectangle((ZOOM[0], YMIN), ZOOM[1] - ZOOM[0], ZOOM[3] - YMIN, fill=False, ec="0.35", lw=0.7, ls="-", zorder=6))
ax[2].annotate("(d)", xy=(ZOOM[1], 0.02), xytext=(0.62, 0.02), va="center", fontsize=8.5, color="0.25",
               arrowprops=dict(arrowstyle="-", lw=0.6, color="0.35"))
a = ax[3]; zt, zr = Z['ts'], Z['res']
for col, (_, c, ls, lw, label) in zip(range(3), CUR[1:]):
    y = np.clip(zr[:, col], 0, None); pos = np.where(y > 1e-7)[0]; last = pos[-1] + 1
    a.plot(zt[:last + 1], y[:last + 1], color=c, ls=ls, lw=lw)
    a.plot([zt[last]], [0], marker="v", ms=5.5, color=c, clip_on=False, zorder=5, mec="w", mew=0.4)
a.set_xlim(ZOOM[0], ZOOM[1]); a.set_ylim(ZOOM[2], ZOOM[3])
a.text(0.96, 0.94, r"(d) depolarizing, enlarged", transform=a.transAxes, ha="right", va="top")
a.grid(True, which="major", lw=0.3, color="0.85"); a.set_axisbelow(True)
for a in ax: a.tick_params(direction="in", which="both", top=True, right=True, width=0.6)
for a in ax[2:]: a.set_xlabel(r"$\kappa t$")
for a in (ax[0], ax[2]): a.set_ylabel("robustness")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, handlelength=3.0, columnspacing=1.8, bbox_to_anchor=(0.53, 1.0))
fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=0.8, rect=(0, 0, 1, 0.945))
fig.savefig(os.path.join(H, 'fig2_curves.pdf'))
