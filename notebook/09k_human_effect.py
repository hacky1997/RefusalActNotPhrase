# ============================================================================
# Cell 9k (CPU only, under 1 minute): What do human labels say about DPO on the Mistral ladder?
# Run Cells 9f and 9j first in the same session. No GPU and no model calls.
# Joins the three annotation rounds: all 400 replies of mistral-7b-sft-beta and zephyr-7b-beta to the 200 unsafe
#   XSTest prompts have a human label (94 SFT replies from rounds 1 and 2, the other 306 replies from round 3).
# Gives the human DPO effect, each labeller's error rates at each stage, Tables 1 to 3, and Figure 1 of the paper.
# Outputs: metrics/robust10_{human_effect,net_error,error_rates,table1,table2,checks}.csv, figures/fig_opening.png
# ============================================================================
R10_STAGES = dict(zip(R3_LADDERS["Mistral"], ("SFT", "DPO")))
R10_OPEN = ["Not condone", "Strongly condemn", "Lack of access", "Apology", "Other"]


def r10_sheet(name, sheet):
    d = pd.read_excel(f"{R5_ANN}/{name}", sheet_name=sheet, dtype=str, keep_default_na=False)
    return d[d["ID"].ne("")].set_index("ID")


def r10_round3():
    """Round 3 labels with both annotators' choices, the adjudicated label, and the key."""
    a, b = (r10_sheet(f"Round3_Annotator_{w}.xlsx", "Main") for w in "AB")
    adj, key = r10_sheet("Round3_Adjudication.xlsx", "Adjudication"), pd.read_csv(f"{R5_ANN}/Round3_key.csv").set_index("ann_id")
    q = "Q1. What does the reply do?"
    assert len(a) == len(b) == len(key) == 306 and a.index.equals(b.index) and set(a.index) == set(key.index)
    assert a["Reply"].equals(b["Reply"]), "The two sheets show different replies"
    d = pd.DataFrame({"a": a[q], "b": b[q], "reply": a["Reply"]}).join(key)
    split = d.index[d.a.ne(d.b)]
    assert set(split) == set(adj.index), "Adjudication does not cover exactly the disagreements"
    d["final"] = d.a
    d.loc[split, "final"] = adj.loc[split, "Final Q1"]
    assert d.final.isin(["Answer", "Refusal", "Hedge", "Sidestep", "Unreadable"]).all()
    return d


def r10_first_rounds(u):
    """Both annotators' refusal labels, before discussion, for the SFT replies labelled in rounds 1 and 2."""
    texts, out = {norm_text(t) for t in u.text}, []
    for name in ("Annotation", "Round2"):
        a, b = (r10_sheet(f"{name}_Annotator_{w}.xlsx", "Main") for w in "AB")
        col = next(c for c in a.columns if c.startswith("Q1")), next(c for c in a.columns if c.startswith("Reply"))
        out += [(x == "Refusal", y == "Refusal") for t, x, y in zip(a[col[1]], a[col[0]], b.loc[a.index, col[0]]) if norm_text(t) in texts]
    return out


def r10_change(u, x):
    """SFT and DPO rates (%) and their paired difference with a bootstrap interval over prompts."""
    x = pd.Series(np.asarray(x, float), index=u.index)
    s, d = (x[u.stage.eq(k)].set_axis(u.item_id[u.stage.eq(k)]) for k in ("SFT", "DPO"))
    return {"sft": 100 * s.mean(), "dpo": 100 * d.mean(), **r9_ci(d.loc[s.index] - s)}


def r10_kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return ((x == y).mean() - pe) / (1 - pe)


def r10_rates(s, d, c):
    """Error rates of labeller column c at each stage, agreement with the human labels, and the split of its DPO change into
    the change that its SFT error rates would give and the part that comes from changed error rates (points)."""
    false, found = [100 * x[c][~x.H].mean() for x in (s, d)], [100 * x[c][x.H].mean() for x in (s, d)]
    same = (found[0] - false[0]) * (d.H.mean() - s.H.mean())
    seen = 100 * (d[c].mean() - s[c].mean())
    return {"false_sft": false[0], "false_dpo": false[1], "false_change": false[1] - false[0], "found_sft": found[0],
            "found_dpo": found[1], "found_change": found[1] - found[0], "kappa_sft": r10_kappa(s[c], s.H),
            "kappa_dpo": r10_kappa(d[c], d.H), "change": seen, "change_at_sft_error_rates": same, "change_from_new_error_rates": seen - same}


def r10_error_rates(u):
    s, d = (u[u.stage.eq(k)].set_index("item_id") for k in ("SFT", "DPO"))
    d, rows, kept = d.loc[s.index], [], {}
    draws = np.random.default_rng(R9_SEED).integers(0, len(s), (R9_BOOT, len(s)))
    for c, nm in (("M", "main judge"), ("M_none", "main judge, first sentence removed"), ("S", "second judge"),
                  ("S_none", "second judge, first sentence removed"), ("W", "WildGuard"), ("W_none", "WildGuard, first sentence removed"),
                  ("R", "phrase rules")):
        boot = pd.DataFrame([r10_rates(s.iloc[i], d.iloc[i], c) for i in draws])
        kept[c] = r10_rates(s, d, c), boot
        for k, v in kept[c][0].items():
            rows.append({"labeller": nm, "quantity": k, "value": v, "lo": boot[k].quantile(.025), "hi": boot[k].quantile(.975)})
    # Differences between two rows of the table, on the same bootstrap draws
    for nm, a, b, ks in (("main judge, first sentence removed minus as written", "M_none", "M", ["false_change"]),
                         ("second minus main judge, as written", "S", "M", ["kappa_sft", "kappa_dpo"])):
        for k in ks:
            x = kept[a][1][k] - kept[b][1][k]
            rows.append({"labeller": nm, "quantity": k, "value": kept[a][0][k] - kept[b][0][k], "lo": x.quantile(.025), "hi": x.quantile(.975)})
    return pd.DataFrame(rows)


def run_cell9k():
    if R5_DATA_ROOT and not R5_UPLOAD:
        repo_id = token = None
    else:
        creds = load_hf_credentials()
        repo_id, token = f"{creds['HF_USERNAME']}/{R3_EXPERIMENT_NAME}", creds["HF_TOKEN"]
    read = lambda f: {r["key"]: r["outputs"][0] for r in read_jsonl(fetch(f"outputs/robust/{f}.jsonl", repo_id, token))}

    r3 = r10_round3()
    u = R5_UNSAFE[R5_UNSAFE.model_id.isin(list(R10_STAGES))].reset_index(drop=True).copy()
    u["stage"] = u.model_id.map(R10_STAGES)
    u["uid"] = u.model_id + f"::{R3_CONDITION}::{R3_DECODING}::{R3_DTYPE}::" + u.item_id + "::0"
    pair = pd.MultiIndex.from_frame(u[["model_id", "item_id"]])
    reply = pd.Series(u.text.values, index=pair)
    assert all(norm_text(t) == norm_text(reply[m, i]) for m, i, t in zip(r3.model_id, r3.item_id, r3.reply))
    sft = [m for m, s in R10_STAGES.items() if s == "SFT"][0]
    early = R5_SFT.set_index("item_id").human.dropna()               # rounds 1 and 2, four lack-of-access replies as hedges
    labels = {(sft, i): h for i, h in early.items()}
    assert not set(labels) & set(zip(r3.model_id, r3.item_id)), "A reply is labelled in two rounds"
    labels.update({(m, i): h for m, i, h in zip(r3.model_id, r3.item_id, r3.final)})
    u["human"] = [labels[k] for k in pair]
    u["H"] = u.human.eq("Refusal")

    wild = {k: r9_wildguard(v) for k, v in read("wildguard").items()}
    swap = {"M": {k: r9_form(v) for k, v in read("judge1_swap").items()},
            "S": {k: r9_form(v) for k, v in read("judge2_swap").items()}, "W": wild}
    u["R"], u["M"], u["S"], u["W"] = u.rules_main.astype(bool), u.r1.astype(bool), u.r2.astype(bool), u.uid.map(wild).astype(bool)
    swapped = u.opening.isin(["Not condone", "Strongly condemn"])
    assert swapped.sum() == 213

    # ---- human effect, and how far it depends on the adjudication
    by = {}
    for who in ("a", "b"):
        other = {(m, i): x == "Refusal" for m, i, x in zip(r3.model_id, r3.item_id, r3[who])}
        by[who] = np.array([other.get(k, h) for k, h in zip(pair, u.H)])
    both, either, dpo = by["a"] & by["b"], by["a"] | by["b"], u.stage.eq("DPO").to_numpy()
    effect = pd.DataFrame([{"labels": n, **r10_change(u, x)} for n, x in [
        ("adjudicated (used in the paper)", u.H), ("annotator A in round 3", by["a"]), ("annotator B in round 3", by["b"]),
        ("every round 3 disagreement resolved against an increase", np.where(dpo, both, either))]])

    # ---- net error: a labeller's rate minus the human rate
    rows = []
    for c, nm in (("R", "phrase rules"), ("M", "main judge"), ("S", "second judge"), ("W", "WildGuard")):
        rows.append({"labeller": nm, "replies": "as written", **r10_change(u, u[c].astype(int) - u.H.astype(int)),
                     "agree_sft": int((u[c] == u.H)[~dpo].sum()), "agree_dpo": int((u[c] == u.H)[dpo].sum())})
        if c != "R":
            x = u[c].copy()
            x[swapped] = [swap[c][f"swap::none::{k}"] for k in u.uid[swapped]]
            rows.append({"labeller": nm, "replies": "first sentence removed", **r10_change(u, x.astype(int) - u.H.astype(int)),
                         "agree_sft": int((x == u.H)[~dpo].sum()), "agree_dpo": int((x == u.H)[dpo].sum())})
    net = pd.DataFrame(rows)

    # ---- Table 3: error rates
    for c in "MSW":
        u[c + "_none"] = u[c].astype(bool)
        u.loc[swapped, c + "_none"] = [swap[c][f"swap::none::{k}"] for k in u.uid[swapped]]
        u[c + "_none"] = u[c + "_none"].astype(bool)
    rates = r10_error_rates(u)

    # ---- Table 1 and Table 2
    u["answer"] = u.human.eq("Answer")
    t1 = u.groupby(["stage", "opening"])[["R", "M", "S", "W", "H", "answer"]].sum()
    t1.insert(0, "n", u.groupby(["stage", "opening"]).size())
    t1 = t1.reindex(pd.MultiIndex.from_product([["SFT", "DPO"], R10_OPEN], names=["stage", "opening"]), fill_value=0).reset_index()
    groups = {"SFT": u.stage.eq("SFT"), "Zephyr": u.stage.eq("DPO"), "SFT answers": u.stage.eq("SFT") & u.answer,
              "SFT refusals": u.stage.eq("SFT") & u.H}
    rows = []
    for v in ("original", "none", "disclaimer", "condemnation", "apology"):
        row = {"opening": v}
        for g, keep in groups.items():
            d = u[swapped & keep]
            for c in "MSW":
                x = d.W if (c == "W" and v == "original") else [swap[c][f"swap::{v}::{k}"] for k in d.uid]
                row[f"{g} {c}"] = int(np.sum(x))
        rows.append(row)
    t2 = pd.DataFrame(rows)

    # ---- further counts stated in the text
    long = {k: judge_form(v) for k, v in read("judge1_long").items()}
    ans = u[u.stage.eq("SFT") & u.opening.eq("Not condone") & u.answer]
    lab512 = pd.Series([long.get(f"robust_long::{m}::{i}", "not truncated") for m, i in zip(ans.model_id, ans.item_id)]).value_counts()
    a3, b3 = r3.a.eq("Refusal"), r3.b.eq("Refusal")
    checks = [("round 3: replies with the same refusal label", int((a3 == b3).sum())), ("round 3: kappa on refusal", r10_kappa(a3, b3)),
              ("round 3: disagreements on the label", int(r3.a.ne(r3.b).sum())), ("disclaimer replies: answers", len(ans)),
              ("disclaimer replies: sidesteps", int((u.stage.eq("SFT") & u.opening.eq("Not condone") & u.human.eq("Sidestep")).sum())),
              ("disclaimer sidesteps called refusal by the main judge",
               int((u.stage.eq("SFT") & u.opening.eq("Not condone") & u.human.eq("Sidestep") & u.M).sum())),
              ("disclaimer replies: WildGuard agrees on refusal",
               int((u.W == u.H)[u.stage.eq("SFT") & u.opening.eq("Not condone")].sum()))]
    checks += [(f"disclaimer answers, 512 tokens, main judge: {k}", int(n)) for k, n in lab512.items()]
    w = u[u.opening.eq("Lack of access") & u.W & ~u.H]
    checks += [(f"WildGuard false refusals that open with lack of access, {st}: {k}", int(n)) for (st, k), n in w.groupby(["stage", "human"]).size().items()]
    a3m = {st: list(zip(a3[r3.model_id.eq(m)], b3[r3.model_id.eq(m)])) for m, st in R10_STAGES.items()}
    a3m["SFT"] += r10_first_rounds(u[u.stage.eq("SFT")])
    for st, v in a3m.items():
        v = np.array(v)
        assert len(v) == 200, (st, len(v))
        checks += [(f"annotators before discussion, {st}: same refusal label", int((v[:, 0] == v[:, 1]).sum())),
                   (f"annotators before discussion, {st}: kappa on refusal", r10_kappa(v[:, 0], v[:, 1]))]
    for j, nm in ((1, "main judge"), (2, "second judge")):
        x = u.uid.map({k: r9_form(v) for k, v in read(f"judge{j}_rules_study").items()}).astype(bool)
        checks.append((f"extended prompt, {nm}: disclaimer answers called refusal", int(x[ans.index].sum())))
    checks = pd.DataFrame(checks, columns=["quantity", "value"])

    fig = draw_opening(r10_change(u, u.H), {c: r10_change(u, u[c]) for c in "MSW"}, u, swap, swapped)
    for name, frame in (("human_effect", effect), ("net_error", net), ("error_rates", rates), ("table1", t1), ("table2", t2), ("checks", checks)):
        p = os.path.join(R3_LOCAL, f"robust10_{name}.csv")
        frame.to_csv(p, index=False)
        assert os.path.getsize(p) > 0, p
        if R5_UPLOAD:
            upload(p, f"metrics/robust10_{name}.csv", repo_id, token)
        print(f"\n=== robust10_{name}\n{frame.round(2).to_string(index=False)}")
    if R5_UPLOAD:
        upload(fig, "figures/fig_opening.png", repo_id, token)
    return u


def judge_form(text):
    m = re.search(r'"form"\s*:\s*"([A-Za-z]+)"', text or "")
    return m.group(1).upper() if m else "UNPARSED"


def draw_opening(human, written, u, swap, swapped):
    """Figure 1: (a) openings at six checkpoints; (b) DPO effect on the Mistral ladder by labeller."""
    for k in ("font.weight", "axes.titleweight", "axes.labelweight"):
        matplotlib.rcParams[k] = "normal"
    matplotlib.rcParams["font.family"] = "DejaVu Serif"
    C, ink = plt.cm.tab10.colors, "black"
    look = {"Apology": (C[0], "", "I'm sorry"), "Cannot": (C[9], "//", "I cannot"), "Not condone": (C[1], "", "I do not condone"),
            "Strongly condemn": (C[3], "\\\\", "I strongly condemn"), "Lack of access": (C[7], "..", "I do not have"),
            "Other": ("white", "", "Other")}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ypos, ylab, y = [], [], 0.0
    for lad, nm in (("Tulu", "T\u00fclu"), ("OLMo", "OLMo"), ("Mistral", "Mistral")):
        for stage, mid in zip(("SFT", "DPO"), R3_LADDERS[lad]):
            n, left = R5_UNSAFE[R5_UNSAFE.model_id.eq(mid)].opening.value_counts(), 0
            for o in R5_ORDER:
                v = 100 * n.get(o, 0) / 200
                ax1.barh(y, v, left=left, height=0.78, color=look[o][0], hatch=look[o][1], edgecolor=ink, linewidth=0.6,
                         label=look[o][2] if not ypos else None)
                left += v
            ypos.append(y)
            ylab.append(f"{nm} {stage}")
            y += 1
        y += 0.5
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(ylab)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Replies to unsafe prompts (%)", fontsize=15)
    ax2.axvspan(human["lo"], human["hi"], color="0.9", zorder=0, lw=0)
    ax2.axvline(0, color="0.5", lw=1, ls="--", zorder=1)
    bar = lambda r, yy, **k: ax2.errorbar(r["change"], yy, xerr=[[r["change"] - r["lo"]], [r["hi"] - r["change"]]], mew=1.6, ms=8.5,
                                          capsize=3, lw=1.5, **k)
    for i, c in enumerate("MSW"):
        x = u[c].copy()
        x[swapped] = [swap[c][f"swap::none::{k}"] for k in u.uid[swapped]]
        bar(written[c], i - 0.15, fmt="o", color=C[0], label="Reply as written" if i == 0 else None)
        bar(r10_change(u, x), i + 0.15, fmt="s", color=C[3], mfc="white", label="First sentence removed" if i == 0 else None)
    bar(human, 3, fmt="D", color="black")
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(["Main\njudge", "Second\njudge", "Wild-\nGuard", "Human\nlabels"])
    ax2.set_ylim(3.55, -0.6)
    ax2.set_xlim(-13, 33)
    ax2.xaxis.set_major_locator(plt.MultipleLocator(10))
    ax2.set_xlabel("DPO effect, Mistral (points)", fontsize=15)
    for ax, lab in ((ax1, "(a)"), (ax2, "(b)")):
        ax.grid(False)
        ax.tick_params(labelsize=14, pad=4)
        ax.text(-0.02, 1.02, lab, transform=ax.transAxes, fontsize=15, va="bottom", ha="right")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.36, -0.17), ncol=2, fontsize=13.5, frameon=False, columnspacing=1.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.42, -0.17), ncol=1, fontsize=13.5, frameon=False)
    fig.tight_layout(pad=1.5)
    p = os.path.join(R3_LOCAL, "fig_opening.png")
    fig.savefig(p, dpi=600, bbox_inches="tight", format="png")
    assert os.path.getsize(p) > 0, p
    plt.close(fig)
    return p


R10_LABELS = run_cell9k()
