#!/usr/bin/env python3
"""Fig. 1 (concept): (a) two-time scenario on a time axis, (b) sets of qutrit channels for the maximally mixed input.
Pure drawing (no data). Output: fig1_concept.gle -> fig1_concept.pdf (GLE, Times 8 pt, natural size 18.3 cm x 6.0 cm).
Preamble: no newtxtext/xcolor (they break GLE label placement); delete .gle/ after any preamble change."""
import math, os, re, subprocess, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, VERM, G1, G2, G3, GE = 'rgb255(0,114,178)', 'rgb255(213,94,0)', 'rgb255(240,240,240)', 'rgb255(216,216,216)', 'rgb255(184,184,184)', 'rgb255(225,231,236)'
L = [r"""size 18.3 6.0
begin texpreamble
\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{tgtermes}\usepackage{newtxmath}\usepackage{bbm}
\renewcommand\normalsize{\fontsize{8}{9.6}\selectfont}\AtBeginDocument{\normalsize}
end texpreamble
set texscale none
set lwidth 0.022
set cap round
set arrowsize 0.24
set arrowangle 18
set arrowstyle filled"""]
A = L.append
def text(x, y, s, just='cc', color='black'):
    A(f'set color {color}\nset just {just}\namove {x:.3f} {y:.3f}\ntex "{s}"\nset color black')
def box(cx, cy, w, h, fill='white'):
    A(f'amove {cx - w/2:.3f} {cy - h/2:.3f}\nbox {w:.3f} {h:.3f} fill {fill}')
def arrow(x0, y0, x1, y1): A(f'amove {x0:.3f} {y0:.3f}\naline {x1:.3f} {y1:.3f} arrow end')
def line(x0, y0, x1, y1): A(f'amove {x0:.3f} {y0:.3f}\naline {x1:.3f} {y1:.3f}')
def star(x, y, r, color):
    p = [(x + (r if k % 2 == 0 else 0.42*r)*math.sin(k*math.pi/5), y + (r if k % 2 == 0 else 0.42*r)*math.cos(k*math.pi/5)) for k in range(10)]
    A(f'begin path fill {color}\namove {p[0][0]:.3f} {p[0][1]:.3f}\n' + '\n'.join(f'aline {a:.3f} {b:.3f}' for a, b in p[1:]) + '\nclosepath\nend path')
# ---------------- (a) scenario ----------------
Y, XA, XE, XB = 3.95, 2.5, 5.9, 8.75
text(0.12, 5.72, r'\textbf{(a)}', 'lc'); text(11.32, 5.72, r'\textbf{(b)}', 'lc')
A(f'amove 0.95 {Y}\ncircle 0.30 fill {G1}'); text(0.95, 3.30, r'$\rho_A=\mathbbm{1}/d$')
arrow(1.25, Y, XA - 0.65, Y); box(XA, Y, 1.3, 0.9); text(XA, Y, 'Alice')
arrow(XA - 0.28, 5.35, XA - 0.28, Y + 0.47); text(XA - 0.28, 5.55, '$x$'); arrow(XA + 0.28, Y + 0.45, XA + 0.28, 5.35); text(XA + 0.28, 5.55, '$a$')
arrow(XA + 0.65, Y, XE - 0.62, Y); text((XA + XE)/2 + 0.02, Y + 0.30, r'$\Pi_{a|x}\rho_A\Pi_{a|x}$')
box(XE, Y, 1.2, 1.5, GE); text(XE, Y, r'$\mathcal{E}$')
arrow(XE + 0.6, Y, XB - 0.67, Y); text(7.4, Y + 0.30, r'$\sigma_{a|x}$')
box(XB, Y, 1.3, 0.9); text(XB, Y, 'Bob')
arrow(XB - 0.28, 5.35, XB - 0.28, Y + 0.47); text(XB - 0.28, 5.55, '$y$'); arrow(XB + 0.28, Y + 0.45, XB + 0.28, 5.35); text(XB + 0.28, 5.55, '$b$')
arrow(XB + 0.65, Y, XB + 0.95, Y); text(XB + 1.02, Y, r'$P(a,b|x,y)$', 'lc')
# what each robustness is computed from
A('set lstyle 2'); line(XE, Y - 0.75, XE, 2.78); line(7.4, Y - 0.06, 7.4, 2.78); line(10.2, Y - 0.2, 10.2, 2.78); A('set lstyle 1')
text(XE - 0.55, 2.55, r'state over time $R$'); text(XE, 2.15, r'$\mathrm{TER}$', color=BLUE)
text(7.45, 2.55, 'assemblage'); text(7.4, 2.15, r'$\mathrm{TSR}$', color=BLUE)
text(10.2, 2.55, 'behavior'); text(10.2, 2.15, r'$\mathrm{TNR}$', color=BLUE)
arrow(0.4, 1.0, 10.85, 1.0); text(10.95, 1.0, '$t$', 'lc')
for x, s in ((XA, '$t_A$'), (XB, '$t_B$')): line(x, 0.9, x, 1.1); text(x, 0.65, s)
A('set lstyle 4\nset color rgb255(150,150,150)'); line(XA, 1.1, XA, Y - 0.45); line(XB, 1.1, XB, Y - 0.45); A('set lstyle 1\nset color black')
# ---------------- (b) sets of channels ----------------
cx, cy = 14.78, 2.95
text(11.95, 5.72, r'qutrit channels, $\rho_A=\mathbbm{1}/3$', 'lc')
A(f'amove 11.40 0.35\nbox 6.78 5.05')
def ell(x, y, rx, ry, fill=None, extra=''):
    A(f'{extra}\namove {cx + x:.3f} {cy + y:.3f}\nellipse {rx} {ry}' + (f' fill {fill}' if fill else ''))
ell(-0.35, 0.0, 2.75, 2.2, G1); ell(-0.55, -0.05, 2.0, 1.6, G2); ell(-0.9, -0.1, 1.0, 0.75, G3)
ell(0.35, -0.1, 2.55, 1.0, None, f'set lstyle 2\nset lwidth 0.045\nset color {BLUE}'); A('set lstyle 1\nset lwidth 0.022\nset color black')
text(cx - 0.35, cy + 1.86, r'$\mathrm{TNR}=0$'); text(cx - 0.55, cy + 1.22, r'$\mathrm{TSR}=0$'); text(cx - 0.9, cy - 0.1, r'$\mathcal{R}_g=0$')
text(cx + 0.78, cy - 0.1, r'$\mathrm{TER}=0$', color=BLUE); star(cx + 1.93, cy - 0.1, 0.17, VERM); text(cx + 2.63, cy - 0.1, '?')
A(f'amove {cx + 2.6:.3f} {cy + 1.75:.3f}\ncircle 0.07 fill black'); text(cx + 2.6, cy + 2.05, 'identity')
star(cx + 1.72, cy - 2.3, 0.14, VERM); text(cx + 1.95, cy - 2.3, 'this work', 'lc')
gle = os.path.join(HERE, 'fig1_concept.gle'); open(gle, 'w').write('\n'.join(L) + '\n'); shutil.rmtree(os.path.join(HERE, '.gle'), ignore_errors=True)
r = subprocess.run([os.path.expanduser('~/bin/gle'), '-d', 'pdf', 'fig1_concept.gle'], cwd=HERE, capture_output=True, text=True)
out = re.sub(r'\x1b\[[0-9;]*m', '', r.stdout + r.stderr); print(out[-1500:]); assert r.returncode == 0 and 'outside bounding box' not in out and 'rror' not in out
