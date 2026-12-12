"""Draws docs/architecture.png / .svg (the system figure in README.md).   python docs/make_architecture.py"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'svg.fonttype': 'none'})
INK, MUTE = '#1f2328', '#59636e'
C = dict(sam=('#e8f0fb', '#2f6fbd'), qwen=('#fdf0e1', '#c7751a'), pi=('#e6f4ea', '#2e8b57'), rule=('#f1f2f4', '#7a828c'),
         io=('#ffffff', '#3c434a'))
fig, ax = plt.subplots(figsize=(13.2, 8.0))
ax.set_xlim(0, 132); ax.set_ylim(0, 80); ax.axis('off')


def box(x, y, w, h, kind, title, lines=(), title_size=10.5, size=8.8, lw=1.3, dash=False):
    f, e = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.1', fc=f, ec=e, lw=lw,
                                ls=(0, (4, 2.5)) if dash else '-', zorder=2))
    n = len(lines)
    ty = y + h - 2.6 if n else y + h / 2
    ax.text(x + w / 2, ty, title, ha='center', va='center', fontsize=title_size, color=INK, weight='bold', zorder=3)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, ty - 3.1 - i * 2.75, t, ha='center', va='center', fontsize=size, color=INK, zorder=3)


def arrow(p, q, label=None, rad=0.0, color=INK, lw=1.4, dash=False, lp=None, la='center', size=8.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=13, lw=lw, color=color, zorder=4,
                                 connectionstyle=f'arc3,rad={rad}', ls=(0, (4, 2.5)) if dash else '-', shrinkA=0, shrinkB=0))
    if label:
        x, y = lp or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 1.4)
        ax.text(x, y, label, ha=la, va='center', fontsize=size, color=MUTE, style='italic', zorder=5)


def panel(x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc='#fbfbfc', ec='#c9ced4', lw=1.0, zorder=1))
    ax.text(x + 1.6, y + h - 2.3, label, ha='left', va='center', fontsize=11, color=INK, weight='bold', zorder=3)


def line(*pts):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK, lw=1.4, zorder=4, solid_capstyle='round', solid_joinstyle='round')


# ---------------------------------------------------------------- (a) once per task
panel(1, 62, 130, 17.2, '(a)  Task understanding  —  once per task')
box(4, 63.6, 21, 11, 'io', 'User task', ['text or speech', '"put the scalpel away"'])
box(31, 63.6, 52, 11, 'qwen', 'Qwen  (text only)', ['goal: object $\\rightarrow$ container  ·  scope: which objects the sentence asks for',
                                                   'no container named $\\rightarrow$ the scene\'s default rule decides it'])
box(89, 63.6, 39, 11, 'io', 'Goal  $G$', ['{knife: red box,  gauze: —,  ...}', '"—" = leave it where it is'])
arrow((25, 69.1), (31, 69.1)); arrow((83, 69.1), (89, 69.1))

# ---------------------------------------------------------------- (b) the loop
panel(1, 11, 130, 48.6, '(b)  Closed loop  —  one round per pick-and-place attempt')
# perception
box(4, 43, 21, 11, 'io', 'Side camera', ['arm at the start pose', 'region mask (polygon)'])
box(31, 40.5, 39, 13.5, 'sam', 'SAM 3  (open-vocabulary segmentation)', ['one text prompt per listed kind:', '"long thin metal tool", "white cloth", ...',
                                                                           '+ generic prompt "small object"  (open list)'])
box(31, 27, 39, 10.8, 'rule', 'Instance filters  (rules)', ['score $\\geq$ per-kind threshold  ·  one mask = one kind', 'masks along the region border are dropped'])
box(31, 13.5, 39, 10.8, 'io', 'Table state  $S$', ['{kind: on table | put away}', 'not found = taken to be put away'])
arrow((25, 48.5), (31, 48.5), 'RGB')
arrow((50.5, 40.5), (50.5, 37.8), 'masks, scores', lp=(51.6, 39.15), la='left')
arrow((50.5, 27), (50.5, 24.3))
# open-list branch
box(4, 13.5, 21, 24.3, 'qwen', 'Qwen  (image)', ['names a NEW unlisted', 'thing from a close-up;', 'its container comes', 'from the task text.',
                                                  'Afterwards it is tracked', 'by position, not name'], dash=True)
arrow((31, 33.6), (25, 33.6), 'unlisted', dash=True, lp=(28, 35.0))
arrow((25, 18.9), (31, 18.9), 'added', dash=True, lp=(28, 20.3))
# planner
box(76, 36, 24, 18, 'qwen', 'Qwen  (text only)', ['reads $S$, $G$ and the', 'attempt history;', 'picks the next object', 'or declares DONE'])
box(76, 13.5, 24, 18, 'rule', 'Command  (template)', ['"Pick up the <object>', 'and place it in the', '<container>"', '= the training sentence'])
line((70, 18.9), (73, 18.9), (73, 45)); arrow((73, 45), (76, 45), '$S$', lp=(74.4, 46.4))
arrow((88, 36), (88, 31.5))
# execution
box(106, 40.5, 22, 13.5, 'pi', '$\\pi_{0.5}$  policy  (VLA)', ['side + wrist cameras,', 'joint state', '$\\rightarrow$ joint targets'])
box(106, 27, 22, 10.8, 'io', 'SO-101 arm', ['5-DoF arm + gripper'])
box(106, 13.5, 22, 10.8, 'rule', 'End of attempt  (rules)', ['gripper opens over a', 'container zone, or timeout'])
line((100, 22.5), (103, 22.5), (103, 47.2)); arrow((103, 47.2), (106, 47.2), 'text', lp=(104.4, 48.6))
arrow((117, 40.5), (117, 37.8)); arrow((117, 27), (117, 24.3), 'joint angles', lp=(118, 25.65), la='left')
# reset: back to the camera, around the outside of the panel
line((117, 13.5), (117, 8.2), (2.5, 8.2), (2.5, 48.5)); arrow((2.5, 48.5), (4, 48.5))
ax.text(60, 6.5, 'reset: the arm returns to the start pose; the next round begins with a new picture', ha='center', va='center',
        fontsize=9.2, color=MUTE, style='italic')

# ---------------------------------------------------------------- legend
items = (('sam', 'SAM 3  (perception)', 16), ('qwen', 'Qwen via Ollama  (language, naming)', 26), ('pi', '$\\pi_{0.5}$  (control)', 12),
         ('rule', 'rule-based code', 13), ('io', 'data / hardware', 13))
lx = 5
for kind, label, w in items:
    f, e = C[kind]
    ax.add_patch(FancyBboxPatch((lx, 1.4), 3.2, 2.2, boxstyle='round,pad=0,rounding_size=0.5', fc=f, ec=e, lw=1.2, zorder=3))
    ax.text(lx + 4.2, 2.5, label, ha='left', va='center', fontsize=9, color=INK)
    lx += w + 4.5
ax.plot([lx, lx + 5], [2.5, 2.5], color=INK, lw=1.3, ls=(0, (4, 2.5)))
ax.text(lx + 6, 2.5, 'open-list mode only', ha='left', va='center', fontsize=9, color=INK)

out = Path(__file__).resolve().parent
fig.savefig(out / 'architecture.png', dpi=200, bbox_inches='tight', pad_inches=0.08, facecolor='white')
fig.savefig(out / 'architecture.svg', bbox_inches='tight', pad_inches=0.08, facecolor='white')
print('saved')
