"""Statistics of section 'Test on a large sample' from the sample data/sample_d*.npz (produced by generate_sample.py).
Usage: python sample_statistics.py   ->  data/sample_statistics.json  (+ Horodecki-channel check)"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
out = {}; tot = 0   # lib.py (steering SDP) is needed for the Horodecki-channel check only
for d in (2, 3, 4, 5):
    D = np.load(os.path.join(HERE, 'data', 'sample_d%d.npz' % d))
    E, S, N, V, lab, ch = [D[k] for k in ('PPT_rob', 'TSR', 'TNR', 'V_NSIT', 'label', 'channel')]
    mm = (lab.astype(str) == 'I'); sig = V > 1e-6; z = sig & (E < 1e-6)
    out[d] = dict(rows=int(len(E)), min_TSR_minus_TNR=float((S - N).min()), mm_rows=int(mm.sum()), mm_max_VNSIT=float(V[mm].max()),
                  mm_min_PPT_minus_TSR=float((E - S)[mm].min()), mm_max_TNR=float(N[mm].max()), sig_rows=int(sig.sum()),
                  sig_min_TSR=float(S[sig].min()), sig_min_TNR=float(N[sig].min()), sig_frac_PPT_zero=float(z.sum() / sig.sum()),
                  sig_PPT_zero_channels=sorted(set(ch[z].astype(str))), sig_frac_PPT_below_TSR=float(np.mean((E < S - 1e-6)[sig])))
    tot += len(E); print(d, out[d])
out['total_rows'] = tot
# Horodecki PPT-entangled Choi state (alpha in (3,4]) : TSR for Alice's {Z,F} and for the CGLMP pair
import lib
w = np.exp(2j*np.pi/3); I = np.eye(3)
def horodecki(al):
    psi = sum(np.kron(I[k], I[k]) for k in range(3))/np.sqrt(3); P = np.outer(psi, psi)
    sp = sum(np.outer(np.kron(I[i], I[(i+1) % 3]), np.kron(I[i], I[(i+1) % 3])) for i in range(3))/3
    sm = sum(np.outer(np.kron(I[(i+1) % 3], I[i]), np.kron(I[(i+1) % 3], I[i])) for i in range(3))/3
    return (2*P + al*sp + (5 - al)*sm)/7
bas = lambda al: [np.array([w**(-j*(k + al)) for j in range(3)])/np.sqrt(3) for k in range(3)]
pr = lambda Bs: [[np.outer(v, v.conj()) for v in bx] for bx in Bs]
sets = {'ZF': pr([[I[k].astype(complex) for k in range(3)], bas(0.0)]), 'CGLMP': pr([bas(0.0), bas(0.5)])}
hor = {}
for al in (3.5, 4.0):
    L = horodecki(al).astype(complex); T = L.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
    hor[al] = dict(min_eig=float(np.linalg.eigvalsh(L).min()), min_eig_PT=float(np.linalg.eigvalsh(T).min()),
                   margA_dev=float(abs(np.trace(L.reshape(3, 3, 3, 3), axis1=1, axis2=3) - I/3).max()),
                   realign_norm=float(np.linalg.svd(L.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9), compute_uv=False).sum()))
    for nm, P in sets.items():
        asm = [[np.trace((np.kron(Pa.T, I) @ L).reshape(3, 3, 3, 3), axis1=0, axis2=2) for Pa in Px] for Px in P]
        hor[al]['TSR_' + nm] = float(lib.tsr(asm, P))
    print('Horodecki', al, hor[al])
out['horodecki'] = hor
json.dump(out, open(os.path.join(HERE, 'data', 'sample_statistics.json'), 'w'), indent=1)
