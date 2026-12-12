"""Qutrit channel with a PPT Choi state (TER = 0) and temporal steering (TSR > 0) at the maximally mixed input.
Choi state: the bound entangled state of Vertesi and Brunner [Nat. Commun. 5, 5297 (2014)], filtered on Bob's side
so that Alice's (input) marginal is 1/3.  Output: figures/data/ppt_counterexample.json"""
import os, json, itertools, numpy as np, cvxpy as cp
HERE = os.path.dirname(os.path.abspath(__file__)); I = np.eye(3)
def k(i, j):
    v = np.zeros(9); v[3*i + j] = 1; return v
a = np.sqrt(131/2)
p1 = (k(0, 0) + k(1, 1))/np.sqrt(2); p2 = a/12*(k(0, 1) + k(1, 0)) + k(0, 2)/60 - 3/10*k(2, 1)
p3 = a/12*(k(0, 0) - k(1, 1)) + k(1, 2)/60 + 3/10*k(2, 0); p4 = (-k(0, 1) + k(1, 0) + k(2, 2))/np.sqrt(3)
VB = sum(l*np.outer(p, p) for l, p in zip([3257/6884, 450/1721, 450/1721, 27/6884], (p1, p2, p3, p4)))
r = VB.reshape(3, 3, 3, 3)
# diagonal filter on Bob: tr_B[(1 (x) C) rho] = 1/3 with C = diag(c)
Mj = [r[:, j, :, j] for j in range(3)]                       # <j|_B rho |j>_B, operators on A
offdiag = max(abs(m - np.diag(np.diag(m))).max() for m in Mj)
c = np.linalg.solve(np.array([[Mj[j][i, i] for j in range(3)] for i in range(3)]), np.ones(3)/3)
K = np.kron(I, np.diag(np.sqrt(c))); L = K @ VB @ K.T; rl = L.reshape(3, 3, 3, 3)
out = dict(filter_c=c.tolist(), offdiag_of_marginal_blocks=float(offdiag), trace=float(np.trace(L)),
           min_eig=float(np.linalg.eigvalsh(L).min()), min_eig_PT=float(np.linalg.eigvalsh(rl.transpose(2, 1, 0, 3).reshape(9, 9)).min()),
           input_marginal_dev=float(abs(np.einsum('ijkj->ik', rl) - I/3).max()), output_marginal=np.diag(np.einsum('ijil->jl', rl)).tolist(),
           realignment_norm=float(np.linalg.svd(rl.transpose(0, 2, 1, 3).reshape(9, 9), compute_uv=False).sum()))
p = 1/5; s = np.sqrt(1 - 4*p*p)
A = [np.array([-p, np.sqrt(3)*p, s]), np.array([2*p, 0, s]), np.array([-p, -np.sqrt(3)*p, s])]
M = [[np.outer(v, v), I - np.outer(v, v)] for v in A]         # Alice: three projective two-outcome measurements
sig = [[np.trace((np.kron(m.T, I) @ L).reshape(3, 3, 3, 3), axis1=0, axis2=2) for m in mx] for mx in M]   # E(m^T)/3
lam = list(itertools.product(range(2), repeat=3)); S = 'MOSEK' if 'MOSEK' in cp.installed_solvers() else 'CLARABEL'
sv = [cp.Variable((3, 3), hermitian=True) for _ in lam]; cons = [v >> 0 for v in sv]
for x in range(3):
    for o in range(2): cons.append(sum(sv[n] for n, l in enumerate(lam) if l[x] == o) - sig[x][o] >> 0)
pr = cp.Problem(cp.Minimize(cp.real(sum(cp.trace(v) for v in sv)) - 1), cons); pr.solve(solver=S); out['TSR_primal'] = float(pr.value)
F = [[cp.Variable((3, 3), hermitian=True) for o in range(2)] for x in range(3)]
cons = [F[x][o] >> 0 for x in range(3) for o in range(2)] + [I - sum(F[x][l[x]] for x in range(3)) >> 0 for l in lam]
pd = cp.Problem(cp.Maximize(sum(cp.real(cp.trace(F[x][o] @ sig[x][o])) for x in range(3) for o in range(2)) - 1), cons); pd.solve(solver=S)
Fv = [[(f.value + f.value.conj().T)/2 for f in row] for row in F]
Fv = [[f - min(0, np.linalg.eigvalsh(f).min())*I for f in row] for row in Fv]
mx = max(np.linalg.eigvalsh(sum(Fv[x][l[x]] for x in range(3))).max() for l in lam); Fv = [[f/mx for f in row] for row in Fv]
out['TSR_dual'] = float(pd.value); out['solver'] = S
out['certificate_violation'] = float(sum(np.trace(Fv[x][o] @ sig[x][o]).real for x in range(3) for o in range(2)) - 1)
out['certificate_min_eig_F'] = float(min(np.linalg.eigvalsh(f).min() for row in Fv for f in row))
out['certificate_max_eig_strategy'] = float(max(np.linalg.eigvalsh(sum(Fv[x][l[x]] for x in range(3))).max() for l in lam))
out['marginals_equal_dev'] = float(max(abs(sum(sig[x]) - sum(sig[0])).max() for x in range(3)))
json.dump(out, open(os.path.join(HERE, 'data', 'ppt_counterexample.json'), 'w'), indent=1); np.save(os.path.join(HERE, 'data', 'choi_ppt_steerable.npy'), L)
for kk, v in out.items(): print(kk, v)
