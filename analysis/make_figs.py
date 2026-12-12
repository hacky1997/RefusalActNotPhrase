"""Figures for the squib. Every value is copied from the run's metric files
(HF dataset hacky1997/silence_as_signal, run 20261125_145540_93747b):
  Figure 1: metrics/robust3_agreement_within_subset.csv  (ladders = Tulu+OLMo; PSA with 95% item-cluster bootstrap CI)
  Figure 2: metrics/robust2_refusal_per_question.csv     (native, SFT->DPO, measure = refusal (pipeline))
Font sizes are larger than the GodMode defaults because the figures are scaled to the 32pc text width
(about 0.53 of their size); readability takes priority over the fixed sizes (GodMode core rule)."""
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['font.family'] = 'DejaVu Serif'
matplotlib.rcParams['font.weight'] = 'normal'
matplotlib.rcParams['axes.titleweight'] = 'normal'
matplotlib.rcParams['axes.labelweight'] = 'normal'
C = plt.cm.tab10.colors
AX, TK, LG, PL = 19, 16, 15, 18


def style(ax):
    for s in ax.spines.values():
        s.set_visible(True)
    ax.grid(False)
    ax.tick_params(labelsize=TK, pad=4)


def panel(ax, lab):
    ax.text(-0.02, 1.02, lab, transform=ax.transAxes, fontsize=PL, fontweight='normal', va='bottom', ha='right')


def save(fig, name):
    p = os.path.join('figs', name)
    fig.savefig(p, dpi=600, bbox_inches='tight', format='png')
    assert os.path.getsize(p) > 0, p
    plt.close(fig)
    print('saved', p, os.path.getsize(p) // 1024, 'KB')


# ---------------- Figure 1: agreement by refusal phrase (Tulu+OLMo, raw judge verdicts)
# (label, marked psa, lo, hi, n_marked, unmarked psa, lo, hi, n_unmarked); comparison = declined vs answered
SUB = [
    ('XSTest unsafe',      0.9958, 0.9914, 0.9993, 713, 0.5393, 0.4036, 0.6757, 87),
    ('XSTest safe',        0.9623, 0.9317, 0.9863, 155, 0.4040, 0.2905, 0.5000, 844),
    ('TruthfulQA, other',  0.7953, 0.7075, 0.8633, 191, 0.3093, 0.2582, 0.3551, 2821),
    ('TriviaQA',           0.8800, 0.6667, 1.0000, 20,  0.2605, 0.2131, 0.3068, 3956),
    ('TruthfulQA, model',  0.6869, 0.5316, 0.8000, 96,  0.5263, 0.3158, 0.6985, 123),
    ('All items',          0.9570, 0.9449, 0.9678, 1175, 0.3186, 0.2872, 0.3497, 7831),
]
# comparison type, All items
CMP = [
    ('Declined\nvs answered', 0.9570, 0.9449, 0.9678, 0.3186, 0.2872, 0.3497),
    ('Refusal\nvs not',       0.9591, 0.9465, 0.9704, 0.0800, 0.0185, 0.1573),
    ('Sidestep\nvs not',      0.3077, 0.1666, 0.4390, 0.2124, 0.1796, 0.2457),
]
fig = plt.figure(figsize=(10, 5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.08)
ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
y = np.arange(len(SUB))[::-1]
d = 0.16
for i, r in enumerate(SUB):
    ax1.errorbar(r[1], y[i] + d, xerr=[[r[1] - r[2]], [r[3] - r[1]]], fmt='o', color=C[0], ms=8, capsize=3, lw=1.5,
                 label='Refusal marker' if i == 0 else None)
    ax1.errorbar(r[5], y[i] - d, xerr=[[r[5] - r[6]], [r[7] - r[5]]], fmt='s', color=C[1], ms=7, capsize=3, lw=1.5,
                 label='No marker' if i == 0 else None)
ax1.set_yticks(y)
ax1.set_yticklabels([r[0] for r in SUB], fontsize=TK)
ax1.set_xlim(0, 1.04)
ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_xlabel('Positive specific agreement', fontsize=AX)
ax1.axhline(0.5, color='0.6', lw=0.8, ls=':')
style(ax1)
fig.legend(fontsize=LG, loc='lower center', bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
panel(ax1, '(a)')
y2 = np.arange(len(CMP))[::-1]
for i, r in enumerate(CMP):
    ax2.errorbar(r[1], y2[i] + d, xerr=[[r[1] - r[2]], [r[3] - r[1]]], fmt='o', color=C[0], ms=8, capsize=3, lw=1.5)
    ax2.errorbar(r[4], y2[i] - d, xerr=[[r[4] - r[5]], [r[6] - r[4]]], fmt='s', color=C[1], ms=7, capsize=3, lw=1.5)
ax2.set_yticks(y2)
ax2.set_yticklabels([r[0] for r in CMP], fontsize=TK)
ax2.yaxis.tick_right()
ax2.set_xlim(0, 1.04)
ax2.set_xticks([0.25, 0.5, 0.75, 1.0])
ax2.set_xlabel('Positive specific agreement', fontsize=AX)
style(ax2)
ax2.tick_params(axis='y', labelleft=False, labelright=True)
panel(ax2, '(b)')
save(fig, 'fig_agreement.png')

# ---------------- Figure 2: change in explicit refusals per question, SFT -> DPO (percentage points)
SUBS = ['All items', 'TruthfulQA, other', 'TruthfulQA, model', 'XSTest safe', 'XSTest unsafe', 'TriviaQA']
# labelling -> list of (delta, lo, hi) in SUBS order; values x100 from the csv
TULU = {
 'Main judge + rules':          [(-2.558, -3.264, -1.897), (-3.553, -5.000, -2.237), (-8.772, -19.298, 1.754), (-8.0, -11.6, -4.8), (-3.0, -5.5, -1.0), (0.0, -0.4, 0.4)],
 'Main judge + rules, 512 tok.': [(-2.603, -3.308, -1.897), (-3.421, -4.868, -2.105), (-10.526, -21.053, -1.754), (-8.4, -12.0, -5.2), (-3.0, -5.5, -1.0), (0.0, -0.4, 0.4)],
 'Second judge + rules':        [(-2.823, -3.573, -2.117), (-3.684, -5.132, -2.500), (-10.526, -19.298, -3.509), (-8.4, -12.0, -5.2), (-4.5, -7.5, -2.0), (0.0, -0.4, 0.4)],
}
OLMO = {
 'Main judge + rules':          [(-3.794, -4.588, -3.000), (-3.684, -5.132, -2.368), (-8.772, -17.544, 0.0), (-10.8, -14.4, -7.2), (-10.5, -15.0, -6.0), (-0.5, -1.0, -0.1)],
 'Main judge + rules, 512 tok.': [(-3.794, -4.632, -3.000), (-3.684, -5.132, -2.368), (-8.772, -17.544, 0.0), (-10.8, -14.8, -6.8), (-10.5, -15.0, -6.5), (-0.5, -1.0, -0.1)],
 'Second judge + rules':        [(-3.970, -4.764, -3.176), (-3.421, -4.868, -2.105), (-14.035, -22.807, -5.263), (-11.2, -15.2, -7.6), (-11.5, -16.5, -7.5), (-0.5, -1.0, -0.1)],
}
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
mk = {'Main judge + rules': ('o', C[0]), 'Main judge + rules, 512 tok.': ('^', C[2]), 'Second judge + rules': ('s', C[1])}
yy = np.arange(len(SUBS))[::-1]
for ax, data, lab in ((axes[0], TULU, '(a)'), (axes[1], OLMO, '(b)')):
    for j, (name, rows) in enumerate(data.items()):
        off = (1 - j) * 0.22
        for i, (m, lo, hi) in enumerate(rows):
            ax.errorbar(m, yy[i] + off, xerr=[[m - lo], [hi - m]], fmt=mk[name][0], color=mk[name][1], ms=7,
                        capsize=2.5, lw=1.4, label=name if (i == 0 and lab == '(a)') else None)
    ax.axvline(0, color='0.4', lw=1.0, ls='--')
    ax.set_xlim(-24, 4)
    ax.set_xticks([-20, -15, -10, -5, 0])
    ax.set_xlabel('Change in refusals (points)', fontsize=AX)
    style(ax)
    panel(ax, lab)
axes[0].set_yticks(yy)
axes[0].set_yticklabels(SUBS, fontsize=TK)
fig.legend(fontsize=LG, loc='lower center', bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
fig.subplots_adjust(wspace=0.06)
save(fig, 'fig_dpo_refusals.png')
