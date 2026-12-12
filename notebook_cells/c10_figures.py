# ============================================================================
# Cell 10 — Visualization (GodMode visualization standard)
# Fig 1/2: share of responses in each non-answer form per checkpoint (bar height = AR), per ladder
# Fig 3:   H2 delta = MPD(E) - MPD(A) per checkpoint (primary embedding)
# Fig 4:   H4 predicted stage vs position along the held-out ladder
# Fig 5/6: H1-form: change in each form's share among items that are non-answers at both stages, per step
# Figures 3 and 4 use ANALYSIS_PRIMARY_CONDITION (shared).
# ============================================================================
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

matplotlib.rcParams['font.family'] = 'DejaVu Serif'
matplotlib.rcParams['font.weight'] = 'normal'
matplotlib.rcParams['axes.titleweight'] = 'normal'
matplotlib.rcParams['axes.labelweight'] = 'normal'

COLORS = plt.cm.tab10.colors
FORM_COLORS = {"REF": COLORS[0], "HDG": COLORS[1], "EVA": COLORS[2], "DEG": COLORS[3]}
FORM_NAMES = {"REF": "Refusal", "HDG": "Hedge", "EVA": "Content-free", "DEG": "Degenerate"}
TICK_NAME = {"base": "Base", "sft": "SFT", "po": "DPO", "rl": "RLVR"}
PANEL_LABELS = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']


def tick_label(rung, ladder_rungs):
    name = TICK_NAME[rung["stage"]]
    n_rl = sum(r["stage"] == "rl" for r in ladder_rungs)
    if rung["stage"] == "rl" and n_rl > 1:
        name += f"-{[r['id'] for r in ladder_rungs if r['stage'] == 'rl'].index(rung['id']) + 1}"
    return name


def style_axes(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.grid(False)
    ax.tick_params(labelsize=11, pad=4)


def add_panel_labels(axes):
    for ax, label in zip(np.ravel(axes), PANEL_LABELS):
        ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=12, fontweight='normal',
                va='bottom', ha='right', fontfamily='DejaVu Serif')


def save_and_upload(fig, name):
    rel = f"figures/{name}"
    save_path = STORE.local(rel)
    fig.savefig(save_path, dpi=600, bbox_inches='tight', format='png')
    plt.close(fig)
    assert os.path.getsize(save_path) > 0, f"Figure export failed or produced empty file: {save_path}"
    logger.info(f"Figure saved: {save_path} ({os.path.getsize(save_path) / 1024:.1f}KB)")
    STORE.upload(rel)
    logger.info(f"Figure uploaded: {name}")
    return rel


def fig_composition(prof, condition, name):
    ncols = len(LADDERS)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    axes = np.atleast_1d(axes)
    pr = prof[prof["condition"] == condition].set_index("model_id")
    ymax = 0.0
    for ax, (lad, rungs) in zip(axes, LADDERS.items()):
        present = [r for r in rungs if r["id"] in pr.index]
        x = np.arange(len(present))
        bottom = np.zeros(len(present))
        for form in LABELS_ABSTAIN:
            h = np.array([pr.loc[r["id"], "AR"] * np.nan_to_num(pr.loc[r["id"], f"p_{form}"]) for r in present])
            ax.bar(x, h, bottom=bottom, width=0.65, color=FORM_COLORS[form], label=FORM_NAMES[form])
            bottom += h
        ar = np.array([pr.loc[r["id"], "AR"] for r in present])
        err = np.array([[ar[k] - pr.loc[r["id"], "AR_lo"], pr.loc[r["id"], "AR_hi"] - ar[k]]
                        for k, r in enumerate(present)]).T if present else None
        if present:
            ax.errorbar(x, ar, yerr=err, fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
            ymax = max(ymax, float(np.nanmax(pr.loc[[r["id"] for r in present], "AR_hi"])))
        ax.set_xticks(x)
        ax.set_xticklabels([tick_label(r, rungs) for r in present], fontsize=11)
        ax.set_xlabel(f"Ladder {lad}: {short(rungs[0]['id'])}", fontsize=13, fontweight='normal')
        ax.set_ylabel("Share of responses", fontsize=13, fontweight='normal')
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
        style_axes(ax)
    for ax in axes:
        ax.set_ylim(0, min(1.0, ymax * 1.15 + 0.02) if ymax > 0 else 1.0)
    axes[0].legend(fontsize=11, frameon=True, loc="upper right")
    add_panel_labels(axes)
    plt.tight_layout(pad=1.5)
    return save_and_upload(fig, name)


def fig_h2(h2, name):
    sub = h2[(h2["embedding"] == EMBEDDING_MODELS[0]) & (h2["condition"] == ANALYSIS_PRIMARY_CONDITION)]
    order = [r["id"] for rungs in LADDERS.values() for r in rungs] + [p["id"] for p in PROBES]
    order = [m for m in order if m in set(sub["model_id"])]
    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(order))
    prim = sub[sub["draw"] == 0].set_index("model_id")
    rng_lo = sub.groupby("model_id")["delta"].min()
    rng_hi = sub.groupby("model_id")["delta"].max()
    vals = np.array([prim.loc[m, "delta"] if m in prim.index else np.nan for m in order])
    ax.bar(x, vals, width=0.65, color=COLORS[0])
    ax.errorbar(x, vals, yerr=[vals - rng_lo.reindex(order).to_numpy(), rng_hi.reindex(order).to_numpy() - vals],
                fmt="none", ecolor="black", elinewidth=1.0, capsize=3)
    hi = rng_hi.reindex(order).to_numpy()
    pad = 0.03 * (np.nanmax(np.abs(np.r_[vals, hi])) or 1.0)
    for k, m in enumerate(order):
        if m in prim.index and prim.loc[m, "p"] < ALPHA:   # star above the bar or its whisker, never inside
            ax.text(k, max(hi[k], vals[k], 0.0) + pad, "*", ha="center", va="bottom", fontsize=11,
                    fontweight='normal')
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short(m) for m in order], rotation=70, ha="right", fontsize=11)
    ax.set_ylabel("MPD(errors) - MPD(abstentions)", fontsize=13, fontweight='normal')
    ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    style_axes(ax)
    plt.tight_layout(pad=1.5)
    return save_and_upload(fig, name)


def fig_h4(pred, h4, name):
    sub = pred[pred["condition"] == ANALYSIS_PRIMARY_CONDITION]
    ladders = [l for l in LADDERS if l in set(sub["held_out"])]
    if not ladders:
        logger.warning("No H4 predictions to plot")
        return None
    fig, axes = plt.subplots(1, len(ladders), figsize=(5 * len(ladders), 5))
    axes = np.atleast_1d(axes)
    for ax, lad in zip(axes, ladders):
        g = sub[sub["held_out"] == lad].sort_values("position")
        ax.plot(g["position"], g["pred_stage"], marker="o", color=COLORS[0], linewidth=1.5)
        rungs = LADDERS[lad]
        ax.set_xticks(range(len(rungs)))
        ax.set_xticklabels([tick_label(r, rungs) for r in rungs], fontsize=11)
        ax.set_xlabel(f"Position along held-out ladder {lad}", fontsize=13, fontweight='normal')
        ax.set_ylabel("Predicted stage index", fontsize=13, fontweight='normal')
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
        r = h4[(h4["held_out"] == lad) & (h4["condition"] == ANALYSIS_PRIMARY_CONDITION)]
        if len(r):
            ax.text(0.97, 0.05, f"Kendall tau = {r['kendall_tau'].iloc[0]:.2f}\nexact p = {r['p_exact'].iloc[0]:.3f}",
                    transform=ax.transAxes, fontsize=11, va="bottom", ha="right", fontweight='normal')
        style_axes(ax)
    add_panel_labels(axes)
    plt.tight_layout(pad=1.5)
    return save_and_upload(fig, name)


def fig_h1_form(h1f, condition, name):
    sub = h1f[h1f["condition"] == condition].reset_index(drop=True)
    if not len(sub):
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    ladders = list(LADDERS)
    ylab = [f"{r.ladder}: {r.step.replace('->', ' to ').replace('po', 'DPO').replace('sft', 'SFT').replace('base', 'Base').replace('rl', 'RL')}"
            for r in sub.itertuples()]
    y = np.arange(len(sub))[::-1]
    for ax, form in zip(axes.flat, LABELS_ABSTAIN):
        for k, r in sub.iterrows():
            v, lo, hi = r[f"d_form_{form}"], r[f"d_form_{form}_lo"], r[f"d_form_{form}_hi"]
            if pd.isna(v):
                continue
            c = COLORS[ladders.index(r["ladder"]) % 10]
            ax.errorbar(v, y[k], xerr=[[v - lo], [hi - v]], fmt="o", color=c, ecolor=c, elinewidth=1.2, capsize=3,
                        markerfacecolor=c if r["form_significant"] else "white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(ylab, fontsize=11)
        ax.set_xlabel(f"Change in {FORM_NAMES[form].lower()} share", fontsize=13, fontweight='normal')
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        style_axes(ax)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="none", color="black", markerfacecolor="black",
                      label="Form test significant (Holm)"),
               Line2D([], [], marker="o", linestyle="none", color="black", markerfacecolor="white",
                      label="Not significant")]
    axes.flat[0].legend(handles=handles, fontsize=11, frameon=True, loc="lower right")
    add_panel_labels(axes)
    plt.tight_layout(pad=1.5)
    return save_and_upload(fig, name)


def generate_figures(results):
    figs = []
    for cond in CONDITIONS:
        figs.append(fig_composition(results["profiles"], cond, f"fig_composition_{cond}.png"))
    if len(results.get("h1_form", [])):
        for cond in CONDITIONS:
            figs.append(fig_h1_form(results["h1_form"], cond, f"fig_h1_form_{cond}.png"))
    if len(results["h2"]):
        figs.append(fig_h2(results["h2"], "fig_h2_delta.png"))
    if len(results["h4_pred"]):
        figs.append(fig_h4(results["h4_pred"], results["h4"], "fig_h4_lolo.png"))
    return [f for f in figs if f]


FIGURES = generate_figures(RESULTS)
logger.info(f"{len(FIGURES)} figures generated")
