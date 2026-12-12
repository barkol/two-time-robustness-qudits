# Data and code for "Temporal steering with a positive state over time: robustness hierarchy of two-time correlations in qudits"

K. Bartkiewicz and D. Maskalaniec

This deposit contains every number, table entry and figure of the paper, together with the code that produces them.
All scripts were rerun from a clean copy of this directory and reproduced the stored files exactly.

## Requirements

Python 3.13 with the packages of `requirements.txt`. **The published numbers require the MOSEK solver** (free academic licence).
With open-source solvers most values agree to about 1e-4, but the threshold of temporal nonlocality in depolarizing noise,
which is found by bisection, changes from 0.6962 to 0.632; `compute_curves.py` and `extra_checks.py` therefore stop if MOSEK is missing.
`plot_curves.py` needs LaTeX (matplotlib `text.usetex`), `draw_concept_figure.py` needs GLE (https://glx.sourceforge.io) and LaTeX.

## Scripts

| script | produces | time | content of the paper |
|---|---|---|---|
| `compute_curves.py` | `data/curves.npz` | 2 min | numerical check of Theorem 1 (d = 2, 3, 5), spectrum of the state over time for the identity channel, robustnesses of a qutrit in three noise channels (Fig. 2), thresholds 0.6962 and 0.6830 |
| `compute_zoom.py` | `data/curves_zoom.npz` | 10 s | panel (d) of Fig. 2: TSR and TNR of a qutrit in depolarizing noise on a dense grid of 65 times between 0.28 and 0.44 |
| `plot_curves.py` | `fig2_curves.pdf` | 2 s | Fig. 2 (loads `data/curves.npz` and `data/curves_zoom.npz` only) |
| `ppt_counterexample.py` | `data/ppt_counterexample.json`, `data/choi_ppt_steerable.npy` | 2 s | qutrit channel with a positive state over time and temporal steering: state, filter, primal and dual value of the steering robustness, dual certificate |
| `sample_statistics.py` | `data/sample_statistics.json` | 3 s | Table 1 and the check of the channel with the bound entangled Choi state of Horodecki et al. |
| `extra_checks.py` | `data/extra_checks.json` | 6 s | locality for the bases Z and F in three channels at all times; state over time built from Gell-Mann observables |
| `draw_concept_figure.py` | `fig1_concept.pdf` | 1 s | Fig. 1 (drawing only) |
| `generate_sample.py` | `data/sample_d*.npz` | about 50 core-hours | the sample of random configurations behind Table 1 (see below); resumable, `--workers N` |
| `lib.py` | n/a | n/a | noise channels, semidefinite program for TSR, linear program for TNR |

Run, e.g., `python compute_curves.py && python compute_zoom.py && python plot_curves.py`.

## Map from the numbers of the paper to the files

| quantity in the paper | file | key | value |
|---|---|---|---|
| TER, TSR(Z,F), TSR(CGLMP), TNR(CGLMP) for the identity channel | `curves.npz` | `res_depol[0, (0, 3, 1, 2)]` | 1, 0.2679, 0.2222, 0.1455 |
| threshold of TNR in depolarizing noise | `curves.npz` | `v_cglmp` | 0.6962 |
| threshold of TSR(Z,F) in depolarizing noise | `curves.npz` | `v_steer_ZF` | 0.6830 |
| TSR of the channel with a positive state over time | `ppt_counterexample.json` | `TSR_primal`, `TSR_dual` | 1.751e-4 |
| filter | `ppt_counterexample.json` | `filter_c` | 0.6654, 0.6654, 231.0 |
| Table 1 | `sample_statistics.json` | `rows`, `min_TSR_minus_TNR`, `mm_rows`, `mm_min_PPT_minus_TSR`, `sig_frac_PPT_zero` for each d | see table |
| channel of Horodecki et al., parameter 3.5 | `sample_statistics.json` | `horodecki["3.5"]` | TSR = 0 for both sets of bases |
| TNR < 1e-9 for Z and F | `extra_checks.json` | `max_TNR_ZF_over_time` | at most 5.3e-10 |

In `curves.npz` the arrays `res_amp`, `res_phase`, `res_depol` have one row per time `ts` (in units of 1/kappa) and the columns
TER (negativity of the Choi state), TSR for the CGLMP bases of Alice, TNR for the CGLMP bases, TSR for Alice measuring Z and F,
and the smallest eigenvalue of the partial transpose of the Choi state.

In `curves_zoom.npz` the array `res` has one row per time `ts` and the columns TSR for Alice measuring Z and F, TSR for the CGLMP bases
and TNR for the CGLMP bases (names in `columns`).

## The sample of random configurations (`data/sample_d2.npz` ... `sample_d5.npz`)

100 180 rows for each d = 2, 3, 4 and 20 300 rows for d = 5 (320 840 in total). Each row is one configuration: an input state,
one of the three noise channels (generalized to dimension d as described in the paper) and a time. Alice and Bob measure in
the eigenbasis of the input state and in its Fourier basis. Solver: MOSEK.

| column | meaning |
|---|---|
| `label` | kind of the input state: `I` maximally mixed, `pure` Haar-random pure, `mixed2` random of rank 2, `mixedfull` random of full rank |
| `channel` | `amp` (amplitude damping), `phase` (phase damping), `depol` (depolarizing) |
| `t` | time in units of 1/kappa, log-uniform between 0.02 and 6 |
| `purity` | purity tr(rho_A^2) of the input state |
| `TER` | temporal entanglement robustness of the paper: sum of the moduli of the negative eigenvalues of the state over time |
| `PPT_rob` | PPT robustness of the Choi state, i.e., the generalized robustness of the paper with the cone of PPT operators instead of separable ones |
| `TSR` | temporal steering robustness |
| `TNR` | temporal nonlocality robustness |
| `V_NSIT` | violation of no-signaling in time: trace norm of the change of Bob's marginal state caused by Alice's choice of setting (zero for the maximally mixed input) |

The sample was generated for this paper by `generate_sample.py` with the seed 20261210 and is independent of any earlier
data set. For each d it contains the configurations with the maximally mixed input (180, 180, 180 and 300) and 100 000
(20 000 for d = 5) configurations with a random input state. Rows are computed in chunks of 250, and every chunk has its own
random stream derived from (seed, d, chunk number), so the configurations do not depend on the number of workers or on the
machine. The chunks were computed on two machines (cvxpy 1.8.2 with MOSEK 11.1 and cvxpy 1.9.2 with MOSEK 11.2).

## Versions

Version 1.1.0 adds `compute_zoom.py` and `data/curves_zoom.npz` and replaces Fig. 2 by a four-panel figure with logarithmic axes.
No number of version 1.0.0 has changed.

Version 1.2.0 adds the affiliation of D. Maskalaniec with Adam Mickiewicz University, Poznań, where the work was done.
No code, data file or figure has changed.

## Licence

Code: MIT. Data and figures: CC BY 4.0. See `LICENSE`.
