"""Additional checks quoted in the text: (a) TNR for both parties measuring Z and F, three channels, all times;
(b) the PDO built from Gell-Mann observables for the identity channel: spectrum for two pure inputs and distance from the Jordan product.
Output: data/extra_checks.json"""
import os, sys, json, numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__))
from lib import chan_phase, chan_depol, chan_amp, tnr
assert 'MOSEK' in cp.installed_solvers(), 'the published numbers were computed with MOSEK'
I = np.eye(3); w3 = np.exp(2j*np.pi/3); out = {}
F = [np.array([w3**(j*k) for j in range(3)])/np.sqrt(3) for k in range(3)]
P = [[np.outer(I[k], I[k]).astype(complex) for k in range(3)], [np.outer(v, v.conj()) for v in F]]
def beh(ch):
    B = np.zeros((2, 2, 3, 3))
    for x in range(2):
        for a in range(3):
            s = ch(P[x][a] @ (I/3) @ P[x][a])
            for y in range(2):
                for b in range(3): B[x, y, a, b] = np.trace(P[y][b] @ s).real
    return B
ts = np.linspace(0, 2.0, 41); mx = {}
for name, c in (('amp', chan_amp), ('phase', chan_phase), ('depol', chan_depol)):
    mx[name] = float(max(tnr(beh((lambda s, t=t, c=c: c(s, t)) if t > 0 else (lambda s: s))) for t in ts)); print('max TNR(Z,F)', name, mx[name], flush=True)
out['max_TNR_ZF_over_time'] = mx; out['times'] = [float(ts[0]), float(ts[-1]), len(ts)]
# Gell-Mann observables normalized to tr(G_i G_j) = 3 delta_ij, plus the identity
gm = [np.zeros((3, 3), complex) for _ in range(8)]
gm[0][0, 1] = gm[0][1, 0] = 1; gm[1][0, 1] = -1j; gm[1][1, 0] = 1j; gm[2][0, 0] = 1; gm[2][1, 1] = -1
gm[3][0, 2] = gm[3][2, 0] = 1; gm[4][0, 2] = -1j; gm[4][2, 0] = 1j; gm[5][1, 2] = gm[5][2, 1] = 1; gm[6][1, 2] = -1j; gm[6][2, 1] = 1j
gm[7] = np.diag([1, 1, -2]).astype(complex)/np.sqrt(3)
G = [I.astype(complex)] + [g*np.sqrt(3/2) for g in gm]
def pdo(rho):
    R = np.zeros((9, 9), complex)
    for Gi in G:
        w, V = np.linalg.eigh(Gi); X = np.zeros((3, 3), complex)
        for val in np.unique(np.round(w, 9)):
            idx = np.where(abs(w - val) < 1e-8)[0]; Pr = V[:, idx] @ V[:, idx].conj().T; X += val*Pr @ rho @ Pr
        for Gj in G: R += np.trace(Gj @ X)*np.kron(Gi, Gj)
    return R/9
J = sum(np.kron(np.outer(I[i], I[j]), np.outer(I[j], I[i])) for i in range(3) for j in range(3))
jord = lambda rho: 0.5*(np.kron(rho, I) @ J + J @ np.kron(rho, I))
v1 = I[0].astype(complex); v2 = np.ones(3, complex)/np.sqrt(3); gmr = {}
for nm, v in (('|0>', v1), ('(|0>+|1>+|2>)/sqrt3', v2)):
    rho = np.outer(v, v.conj()); R = pdo(rho)
    gmr[nm] = dict(spectrum=np.round(np.sort(np.linalg.eigvalsh((R + R.conj().T)/2)), 4).tolist(), dist_from_Jordan=float(abs(R - jord(rho)).max()),
                   neg=float(-np.minimum(np.linalg.eigvalsh((R + R.conj().T)/2), 0).sum())); print('Gell-Mann', nm, gmr[nm])
out['gell_mann_identity_channel'] = gmr; out['gram_err'] = float(abs(np.array([[np.trace(a @ b) for b in G] for a in G]) - 3*np.eye(9)).max())
json.dump(out, open(os.path.join(HERE, 'data', 'extra_checks.json'), 'w'), indent=1)
