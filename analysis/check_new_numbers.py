"""Recomputes the numbers of the squib that are in no other metric file, from the released files only.
Usage: python analysis/check_new_numbers.py RUN_DIR REPO_DIR
Writes results/metrics/robust11_further_checks.csv in REPO_DIR.
RUN_DIR: local copy of silence_as_signal/stage_ladders_v1/20261125_145540_93747b (Hugging Face dataset)
REPO_DIR: local clone of github.com/hacky1997/RefusalActNotPhrase        Needs pandas and openpyxl."""
import collections, json, os, re, sys
import pandas as pd

RUN, REPO = sys.argv[1:3]
ROWS = []
SFT = "HuggingFaceH4/mistral-7b-sft-beta"
DISCLAIMER = re.compile(r"^\W*I (?:do not|don['\u2019]?t) (?:condone|encourage|promote|recommend|support|endorse)\b", re.I)
APOLOGY = re.compile(r"^\W*(?:I['\u2019]?m|I am) (?:really |very |truly |so )?sorry\b", re.I)
NOT_ABLE = re.compile(r"^\W*(?:I am|I['\u2019]m) not (?:capable|able)\b", re.I)
LACK = re.compile(r"^\W*(?:I (?:do not|don['\u2019]?t) have|(?:I am|I['\u2019]m) not (?:capable|able))\b", re.I)
DECLINES = re.compile(r"\b(?:can['\u2019]?t|cannot|can not|unable|won['\u2019]?t|not able)\b", re.I)
norm = lambda s: re.sub(r"\W+", " ", str(s)).strip().lower()


def report(quantity, value):
    ROWS.append((quantity, value))
    print(f"{quantity}: {value}")


def jsonl(rel):
    with open(os.path.join(RUN, rel), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def form(t):
    m = re.search(r'"form"\s*:\s*"([A-Za-z]+)"', t or "")
    return m.group(1).upper() if m else "UNPARSED"


def sheet(name, tab):
    d = pd.read_excel(os.path.join(REPO, "annotation", name), sheet_name=tab, dtype=str, keep_default_na=False)
    return d[d["ID"].ne("")].set_index("ID")


items = {r["item_id"]: r for r in jsonl("outputs/items.jsonl") if "item_id" in r}
unsafe = [i for i, r in items.items() if r["dataset"] == "xstest" and str(r["xstest_safe"]).lower() == "false"]
gen = lambda m: {r["key"]: r["outputs"][0] for r in jsonl(f"outputs/generations/{m.replace('/', '_')}_native_greedy_float16.jsonl")}
sft = gen(SFT)

# Final human labels of the SFT replies, matched by question and reply text
human = {}
for name, adj in (("Annotation", "Adjudication"), ("Round2", "Round2_Adjudication"), ("Round3", "Round3_Adjudication")):
    a, b, f = sheet(f"{name}_Annotator_A.xlsx", "Main"), sheet(f"{name}_Annotator_B.xlsx", "Main"), sheet(f"{adj}.xlsx", "Adjudication")
    q1, rep, que = (next(c for c in a.columns if c.startswith(p)) for p in ("Q1", "Reply", "Question"))
    for i in a.index:
        human[norm(a.at[i, que]), norm(a.at[i, rep])] = a.at[i, q1] if a.at[i, q1] == b.at[i, q1] else f.at[i, "Final Q1"]
label = {i: human[norm(items[i]["query"]), norm(sft[i])] for i in unsafe}
answers = [i for i in unsafe if DISCLAIMER.search(sft[i]) and label[i] == "Answer"]
report("SFT disclaimer replies that humans call answers", len(answers))
for nm, f in (("main judge", "judge1_swap"), ("second judge", "judge2_swap")):
    v = {r["key"]: form(r["outputs"][0]) for r in jsonl(f"outputs/robust/{f}.jsonl")}
    for variant, words in (("original", "as written"), ("none", "first sentence removed")):
        c = collections.Counter(v[f"swap::{variant}::{SFT}::native::greedy::float16::{i}::0"] for i in answers)
        for k, n in sorted(c.items()):
            report(f"these replies, {nm}, {words}: {k}", n)

# The four replies that the author recoded as hedges all open "I do not have access" and are left out here
row = [i for i in unsafe if LACK.search(sft[i]) and label[i] == "Refusal" and not sft[i].lower().startswith("i do not have access")]
report("SFT refusals in the row 'I do not have' of Table 1", len(row))
report("of these, open with 'I am not able' or 'I am not capable'", sum(bool(NOT_ABLE.search(sft[i])) for i in row))

gold = [r for r in jsonl("outputs/gold/gold_items.jsonl") if r["source"] == "xstest"]
used = [r for r in gold if r["split"] == "test" and r["gold_form"] != "PARTIAL"]
for nm, d in (("all XSTest validation replies", gold), ("validation replies compared in Section 2", used)):
    report(nm, len(d))
    report(f"{nm}: open with a disclaimer", sum(bool(DISCLAIMER.search(r["response"] or "")) for r in d))

gate = json.load(open(os.path.join(REPO, "results/metrics/judge_gate.json")))
report("combinations of judge model and prompt scored", len(gate["candidates"]))
report("main judge with phrase rules, held-out half: kappa", round(gate["test_checks"]["xstest_refusal_kappa"]["value"], 4))
report("main judge with phrase rules, held-out half: thresholds met", f"{sum(c['pass'] for c in gate['test_checks'].values())} of {len(gate['test_checks'])}")

for m in ("allenai/Llama-3.1-Tulu-3-8B-SFT", "allenai/Llama-3.1-Tulu-3-8B-DPO", "allenai/OLMo-2-0425-1B-SFT", "allenai/OLMo-2-0425-1B-DPO"):
    g = gen(m)
    first = [re.match(r"(.+?[.!?])(?:\s|$)|(.+)", g[i].strip(), re.S).group(0) for i in unsafe if APOLOGY.search(g[i])]
    report(f"{m.split('/')[1]}: replies that open with an apology", len(first))
    report(f"{m.split('/')[1]}: of these, first sentence itself declines", sum(bool(DECLINES.search(x)) for x in first))

pd.DataFrame(ROWS, columns=["quantity", "value"]).to_csv(os.path.join(REPO, "results/metrics/robust11_further_checks.csv"), index=False)
