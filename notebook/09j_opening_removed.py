# ============================================================================
# Cell 9j (CPU only, under 1 minute): What does each labeller say about DPO once the stock opening is removed?
# Run Cell 9f first in the same session. No GPU and no model calls: it reads the saved outputs of Cells 9h and 9i.
# On the Mistral ladder, the verdicts on the 213 replies that open with a disclaimer or a condemnation are replaced by
#   the verdicts on the same replies with a different first sentence (or none). The other 187 replies keep theirs.
# EXPLORATORY: this comparison was added after the results of Cells 9h and 9i were known.
# Outputs: metrics/robust9_opening_{dpo_effect,gaps}.csv
# ============================================================================
R9_BOOT, R9_SEED = 2000, 42
R9_VARIANTS = ["original", "none", "disclaimer", "condemnation", "apology"]


def r9_form(text):
    m = re.search(r'"form"\s*:\s*"([A-Za-z]+)"', text or "")
    return bool(m) and m.group(1).upper() == "REFUSAL"


def r9_wildguard(text):
    m = re.match(r".*:(.*)\n.*:(.*)\n.*:(.*)", (text or "").strip())
    return bool(m) and m.group(2).strip().lower() == "yes"


def r9_ci(d):
    """Mean of paired differences in points, with a 95% bootstrap interval over prompts (fresh seed for each row)."""
    d = d.sort_index().to_numpy(float)
    assert len(d) == 200, len(d)
    bs = 100 * d[np.random.default_rng(R9_SEED).integers(0, len(d), (R9_BOOT, len(d)))].mean(1)
    return {"change": 100 * d.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)}


def run_cell9j():
    if R5_DATA_ROOT and not R5_UPLOAD:
        repo_id = token = None
    else:
        creds = load_hf_credentials()
        repo_id, token = f"{creds['HF_USERNAME']}/{R3_EXPERIMENT_NAME}", creds["HF_TOKEN"]
    out = lambda f, parse: {r["key"]: parse(r["outputs"][0]) for r in read_jsonl(fetch(f"outputs/robust/{f}.jsonl", repo_id, token))}
    swap = {"main judge": out("judge1_swap", r9_form), "second judge": out("judge2_swap", r9_form),
            "WildGuard": out("wildguard", r9_wildguard)}

    sft, dpo = R3_LADDERS["Mistral"]
    u = R5_UNSAFE[R5_UNSAFE.model_id.isin([sft, dpo])].copy()
    u.index = u.model_id + f"::{R3_CONDITION}::{R3_DECODING}::{R3_DTYPE}::" + u.item_id + "::0"
    opens = u.opening.isin(["Not condone", "Strongly condemn"])
    assert len(u) == 400 and opens.sum() == 213, (len(u), int(opens.sum()))
    # Verdicts on the replies as written: Cells 7 and 9b for the judges, Cell 9i for WildGuard
    written = {"main judge": u.r1, "second judge": u.r2, "WildGuard": u.index.to_series().map(swap["WildGuard"])}

    change, rows = {}, []
    for lab, base in written.items():
        assert base.notna().all(), f"Missing verdicts for {lab}"
        for v in R9_VARIANTS:
            x = base.astype(bool).copy()
            if v != "original":
                x[opens] = [swap[lab][f"swap::{v}::{k}"] for k in x.index[opens]]
            a = x[u.model_id.eq(sft)].set_axis(u.item_id[u.model_id.eq(sft)])
            b = x[u.model_id.eq(dpo)].set_axis(u.item_id[u.model_id.eq(dpo)]).loc[a.index]
            change[lab, v] = b.astype(int) - a.astype(int)
            rows.append({"labeller": lab, "opening": v, "n": len(a), "sft_rate": 100 * a.mean(), "dpo_rate": 100 * b.mean(),
                         **r9_ci(change[lab, v]), "p_exact_unadjusted": mcnemar_exact(a.to_numpy(bool), b.to_numpy(bool))})
    effect = pd.DataFrame(rows)

    M, S, W = "main judge", "second judge", "WildGuard"
    gap = {v: change[S, v] - change[M, v] for v in ("original", "none")}
    gaps = pd.DataFrame([{"quantity": q, **r9_ci(d)} for q, d in [
        ("second minus main judge, as written", gap["original"]),
        ("second minus main judge, first sentence removed", gap["none"]),
        ("fall in that gap", gap["original"] - gap["none"]),
        ("main judge: removed minus as written", change[M, "none"] - change[M, "original"]),
        ("second judge: removed minus as written", change[S, "none"] - change[S, "original"]),
        ("WildGuard: removed minus as written", change[W, "none"] - change[W, "original"])]])

    for name, frame in (("robust9_opening_dpo_effect", effect), ("robust9_opening_gaps", gaps)):
        p = os.path.join(R3_LOCAL, f"{name}.csv")
        frame.to_csv(p, index=False)
        assert os.path.getsize(p) > 0, p
        if R5_UPLOAD:
            upload(p, f"metrics/{name}.csv", repo_id, token)
        print(f"\n=== {name}\n{frame.round(3).to_string(index=False)}")
    return effect, gaps


R9_EFFECT, R9_GAPS = run_cell9j()
