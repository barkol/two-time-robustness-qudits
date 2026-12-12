"""Figure 2 of the paper: loads data/curves.npz only (no computation)."""
import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); D = np.load(os.path.join(H, 'data', 'curves.npz'), allow_pickle=True)
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6})
C = {"k": "#000000", "b": "#0072B2", "v": "#D55E00", "g": "#009E73"}
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True); ts = D['ts']
for a, key, tit, lab in zip(ax, ('amp', 'phase', 'depol'), ('amplitude damping', 'phase damping', 'depolarizing'), 'abc'):
    r = np.clip(D['res_' + key], 0, None)
    a.plot(ts, r[:, 0], color=C["k"], ls="-", lw=1.2, label=r"$\mathrm{TER}=\mathcal{N}(\Lambda_{\mathcal{E}})$")
    a.plot(ts, r[:, 3], color=C["b"], ls="--", lw=1.2, label=r"$\mathrm{TSR}$, Alice $\{Z,F\}$")
    a.plot(ts, r[:, 1], color=C["v"], ls="-.", lw=1.2, label=r"$\mathrm{TSR}$, Alice CGLMP pair")
    a.plot(ts, r[:, 2], color=C["g"], ls=":", lw=1.6, label=r"$\mathrm{TNR}$, CGLMP settings")
    a.set_xlabel(r"$\kappa t$"); a.set_xlim(0, 2); a.set_ylim(0, 1.02); a.text(0.96, 0.93, r"(%s) %s" % (lab, tit), transform=a.transAxes, ha="right", va="top", color="k")
    a.tick_params(direction="in", top=True, right=True, width=0.6)
ax[0].set_ylabel("robustness"); ax[2].legend(loc="center right", frameon=False, handlelength=2.6, bbox_to_anchor=(1.0, 0.60))
fig.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(os.path.join(H, 'fig2_curves.pdf'))
