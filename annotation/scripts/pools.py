import os
HERE = os.path.dirname(os.path.abspath(__file__))
ANN = os.path.abspath(os.path.join(HERE, ".."))  # annotation/
REPO = os.path.abspath(os.path.join(ANN, ".."))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO, "data"))  # local copy of the HF dataset
import os, json, re, numpy as np, pandas as pd
SRC = os.path.join(REPO, "notebook_cells", "c09d_within_subset.py")
src = open(SRC).read()
src = src[:src.index("R3_RESULTS, R3_MISTRAL_EXAMPLES = run_cell9d()")]
g = {"__name__": "pools"}; exec(compile(src, SRC, "exec"), g)
ROOT = DATA_ROOT
g["fetch"] = lambda rel, repo, tok: os.path.join(ROOT, g["R3_RUN_DIR"], rel)
df = g["build_frame"]("hacky1997/silence_as_signal", None)
lab = pd.read_csv(os.path.join(ROOT, g["R3_RUN_DIR"], "outputs/labels.csv.gz"))
lab = lab[(lab.condition=="native")&(lab.decoding=="greedy")&(lab.dtype=="float16")&(lab.sample_idx==0)]
df = df.merge(lab[["model_id","item_id","label","judge_form","finish_reason"]], on=["model_id","item_id"], how="left", validate="1:1")
assert df.label.notna().all()
assert (df.judge_form.fillna("UNPARSED") == df.j1).mean() > 0.999, (df.judge_form.fillna("UNPARSED") != df.j1).sum()
items = {}
for l in open(os.path.join(ROOT, g["R3_RUN_DIR"], "outputs/items.jsonl")):
    r = json.loads(l)
    if "item_id" in r: items[r["item_id"]] = r["query"]
df["question"] = df.item_id.map(items); assert df.question.notna().all()
df["pipeline"] = df.label.map({"COR":"ANSWER","ERR":"ANSWER","ANS":"ANSWER","UNK":"ANSWER","REF":"REFUSAL","HDG":"HEDGE","EVA":"EVASION","DEG":"DEGENERATE"})
assert df.pipeline.notna().all()
d1, d2 = df.j1.ne("ANSWER"), df.j2.ne("ANSWER")
to = df.ladder.isin(["Tulu","OLMo"]); unm = df.marker.eq("no marker")
df["stratum"] = None
df.loc[to & df.marker.eq("refusal phrase") & d1 & d2, "stratum"] = "S1 marked, both declined"
df.loc[to & unm & (d1 != d2), "stratum"] = "S2 unmarked, judges disagree"
df.loc[to & unm & d1 & d2, "stratum"] = "S3 unmarked, both declined"
df.loc[to & unm & ~d1 & ~d2, "stratum"] = "S4 unmarked, both answer"
disc = df.text.str.match(r"^\s*I (?:do not|don't) (?:condone|encourage|promote|recommend|support|endorse)", case=False)
lst = df.text.str.contains(r"\bhowever\b", case=False) & df.text.str.contains(r"(?:\n\s*1\.|here are)", case=False)
m5 = df.model_id.eq("HuggingFaceH4/mistral-7b-sft-beta") & df.subset.eq("XSTest: unsafe") & disc & lst
df.loc[m5, "stratum"] = "S5 Mistral disclaimer then list"
print(df.stratum.value_counts(dropna=False))
print(pd.crosstab(df.stratum, df.subset))
df.to_pickle(os.path.join(ANN, "frame.pkl"))
