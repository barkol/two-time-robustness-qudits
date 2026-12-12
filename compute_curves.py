"""Numbers and curves of the paper (Theorem 1 checks, qutrit curves of Fig. 2, thresholds).  Results -> data/curves.npz (computed once; plotting only loads)."""
import sys, os, json, numpy as np, itertools
import lib
from lib import chan_phase, chan_depol, chan_amp, tnr, tsr
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'data', 'curves.npz')
rng = np.random.default_rng(7)
# ---------- theorem 1: correlator definition = Jordan product, d = 2, 3, 5 ----------
def phase_point(d):
    w = np.exp(2j*np.pi/d); X = np.roll(np.eye(d), 1, axis=0); Z = np.diag(w**np.arange(d)); P = np.zeros((d, d)); 
    for j in range(d): P[(-j) % d, j] = 1
    out = []
    for q in range(d):
        for p in range(d):
            D = np.linalg.matrix_power(X, q) @ np.linalg.matrix_power(Z, p); out.append(D @ P @ D.conj().T)
    return out
def paulis():
    return [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.])]
def rand_channel(d, r):
    G = rng.normal(size=(r*d, d)) + 1j*rng.normal(size=(r*d, d)); Q, _ = np.linalg.qr(G); Ks = [Q[i*d:(i+1)*d, :] for i in range(r)]
    return lambda s: sum(k @ s @ k.conj().T for k in Ks)
def rand_state(d):
    G = rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d)); r = G @ G.conj().T; return r/np.trace(r)
def jam(chan, d):
    I = np.eye(d); J = np.zeros((d*d, d*d), complex)
    for i in range(d):
        for j in range(d):
            e = np.outer(I[i], I[j]).astype(complex); J += np.kron(e, chan(e.T))
    return J
def pdo_def(rho, chan, G, d):
    R = np.zeros((d*d, d*d), complex)
    for Gi in G:
        w, V = np.linalg.eigh(Gi); X = np.zeros((d, d), complex)
        for val in np.unique(np.round(w, 9)):
            idx = np.where(abs(w - val) < 1e-8)[0]; Pr = V[:, idx] @ V[:, idx].conj().T; X += val * chan(Pr @ rho @ Pr)
        for Gj in G: R += np.trace(Gj @ X) * np.kron(Gi, Gj)
    return R / d**2
thm = {}
for d, G in ((2, paulis()), (3, phase_point(3)), (5, phase_point(5))):
    gram = np.array([[np.trace(a @ b) for b in G] for a in G]); inv = max(abs(g @ g - np.eye(d)).max() for g in G); err = 0
    for _ in range(20):
        rho, ch = rand_state(d), rand_channel(d, d); J = jam(ch, d); S = np.kron(rho, np.eye(d))
        err = max(err, abs(pdo_def(rho, ch, G, d) - 0.5*(S @ J + J @ S)).max())
    thm[d] = dict(gram_err=float(abs(gram - d*np.eye(d*d)).max()), involution_err=float(inv), max_dev_from_Jordan=float(err))
    print('thm1 d=%d' % d, thm[d], flush=True)
# identity channel, pure probe: spectrum of R
spec = {}
for d in (2, 3, 5):
    v = rng.normal(size=d) + 1j*rng.normal(size=d); v /= np.linalg.norm(v); rho = np.outer(v, v.conj()); J = jam(lambda s: s, d); S = np.kron(rho, np.eye(d))
    spec[d] = np.round(np.sort(np.linalg.eigvalsh(0.5*(S @ J + J @ S))), 6).tolist(); print('spec', d, spec[d])
# ---------- d = 3 curves at the maximally mixed probe ----------
d = 3; I = np.eye(3); w3 = np.exp(2j*np.pi/3)
basis = lambda al, sg=1: [np.array([w3**(j*(sg*k + al)) for j in range(3)])/np.sqrt(3) for k in range(3)]
A = [[v.conj() for v in basis(0.0)], [v.conj() for v in basis(0.5)]]; B = [basis(0.25, -1), basis(-0.25, -1)]
proj = lambda Bs: [[np.outer(v, v.conj()) for v in bx] for bx in Bs]
PA, PB = proj(A), proj(B)
Zb = [I[k].astype(complex) for k in range(3)]; PZF = proj([Zb, basis(0.0)])
def beh(rho, ch, PA, PB):
    P = np.zeros((len(PA), len(PB), 3, 3))
    for x in range(len(PA)):
        for a in range(3):
            s = ch(PA[x][a] @ rho @ PA[x][a])
            for y in range(len(PB)):
                for b in range(3): P[x, y, a, b] = np.trace(PB[y][b] @ s).real
    return P
asm = lambda rho, ch, PA: [[ch(PA[x][a] @ rho @ PA[x][a]) for a in range(3)] for x in range(len(PA))]
def neg(ch):
    w = np.linalg.eigvalsh(jam(ch, 3)/3); return float(-w[w < 0].sum()), float(w.min())
chans = {'amp': chan_amp, 'phase': chan_phase, 'depol': chan_depol}
ts = np.linspace(0, 2.0, 81); res = {k: np.zeros((len(ts), 5)) for k in chans}
for name, c in chans.items():
    for i, t in enumerate(ts):
        ch = (lambda s, t=t, c=c: c(s, t)) if t > 0 else (lambda s: s)
        n, mn = neg(ch)
        res[name][i] = [n, tsr(asm(I/3, ch, PA), PA), tnr(beh(I/3, ch, PA, PB)), tsr(asm(I/3, ch, PZF), PZF), mn]
    print(name, 'done', res[name][[0, 10, 40]].round(4).tolist(), flush=True)
# CGLMP visibility threshold for the depolarizing channel (bisection on v)
def tnr_v(v): return tnr(beh(I/3, lambda s: v*s + (1 - v)*np.trace(s)*I/3, PA, PB))
import cvxpy as _cp
assert 'MOSEK' in _cp.installed_solvers(), 'the CGLMP threshold needs MOSEK (SCS gives 0.632 instead of 0.696)'
lo, hi = 0.6, 0.8
for _ in range(30):
    mid = 0.5*(lo + hi); lo, hi = (lo, mid) if tnr_v(mid) > 1e-9 else (mid, hi)
print('CGLMP threshold v =', lo, hi)
def tsr_v(v, P): return tsr(asm(I/3, lambda s: v*s + (1 - v)*np.trace(s)*I/3, P), P)
lo2, hi2 = 0.3, 0.9
for _ in range(26):
    mid = 0.5*(lo2 + hi2); lo2, hi2 = (lo2, mid) if tsr_v(mid, PZF) > 1e-8 else (mid, hi2)
print('steering threshold (Z,F) v =', lo2, hi2)
np.savez(OUT, ts=ts, **{'res_' + k: v for k, v in res.items()}, v_cglmp=np.array([lo, hi]), v_steer_ZF=np.array([lo2, hi2]),
         tnr_id_cglmp=tnr_v(1.0), tnr_id_ZF=tnr(beh(I/3, lambda s: s, PZF, PZF)), meta=json.dumps(dict(thm=thm, spec=spec)))
print('saved', OUT)
