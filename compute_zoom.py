"""Dense depolarizing curves near the vanishing points, for panel (d) of Fig. 2.
Results -> data/curves_zoom.npz (computed once; plotting only loads)."""
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, 'data', 'curves_zoom.npz')
if os.path.exists(OUT): sys.exit(0)

from lib import chan_depol, tnr, tsr
I = np.eye(3); w3 = np.exp(2j*np.pi/3)
basis = lambda al, sg=1: [np.array([w3**(j*(sg*k + al)) for j in range(3)])/np.sqrt(3) for k in range(3)]
A = [[v.conj() for v in basis(0.0)], [v.conj() for v in basis(0.5)]]; B = [basis(0.25, -1), basis(-0.25, -1)]
proj = lambda Bs: [[np.outer(v, v.conj()) for v in bx] for bx in Bs]
PA, PB = proj(A), proj(B); Zb = [I[k].astype(complex) for k in range(3)]; PZF = proj([Zb, basis(0.0)])
def beh(rho, ch, PA, PB):
    P = np.zeros((len(PA), len(PB), 3, 3))
    for x in range(len(PA)):
        for a in range(3):
            s = ch(PA[x][a] @ rho @ PA[x][a])
            for y in range(len(PB)):
                for b in range(3): P[x, y, a, b] = np.trace(PB[y][b] @ s).real
    return P
asm = lambda rho, ch, PA: [[ch(PA[x][a] @ rho @ PA[x][a]) for a in range(3)] for x in range(len(PA))]
ts = np.linspace(0.28, 0.44, 65); res = np.zeros((len(ts), 3))
for i, t in enumerate(ts):
    ch = lambda s, t=t: chan_depol(s, t)
    res[i] = [tsr(asm(I/3, ch, PZF), PZF), tsr(asm(I/3, ch, PA), PA), tnr(beh(I/3, ch, PA, PB))]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
np.savez(OUT, ts=ts, res=res, columns=np.array(['TSR_ZF', 'TSR_CGLMP', 'TNR_CGLMP']))
print('saved', OUT)
