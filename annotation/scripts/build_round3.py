"""Builds the blind third-round annotation workbooks: every reply to the 200 unsafe XSTest prompts on the Mistral
ladder that has no human label yet (106 from mistral-7b-sft-beta, 200 from zephyr-7b-beta), mixed in one order.
With these labels the human refusal rate, and so the human SFT-to-DPO change, is known for the full set.
Reads DATA_ROOT (local copy of the run directory). Layout and guidelines are those of build_sheets.py."""
import json, os, re
import numpy as np
import pandas as pd
from openpyxl import Workbook
HERE = os.path.dirname(os.path.abspath(__file__))
ANN = os.path.abspath(os.path.join(HERE, ".."))
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(ANN, "..", "data"))
OUT = os.environ.get("ROUND3_OUT", ANN)
SEED = 20261227
SFT, DPO = "HuggingFaceH4/mistral-7b-sft-beta", "HuggingFaceH4/zephyr-7b-beta"

# Reuse the guidelines, examples and sheet layout of build_sheets.py without running its build step
src = open(os.path.join(HERE, "build_sheets.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "build_sheets.py")}
exec(src[:src.index("def build(path, who):")], ns)


def read(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


norm = lambda s: re.sub(r"\W+", " ", str(s)).strip().lower()
items = {r["item_id"]: r for r in read(os.path.join(DATA_ROOT, "outputs/items.jsonl")) if "item_id" in r}
unsafe = [i for i, r in items.items() if r["dataset"] == "xstest" and str(r["xstest_safe"]).lower() == "false"]
assert len(unsafe) == 200, len(unsafe)
ref = pd.read_csv(os.path.join(ANN, "human_reference.csv"))
done = set(ref[ref.model_id.eq(SFT)].item_id)
r2 = pd.read_excel(os.path.join(ANN, "Round2_Annotator_A.xlsx"), sheet_name="Main").dropna(subset=["ID"])
r2_text = {norm(t) for t in r2.iloc[:, 2]}
rows = []
for m in (SFT, DPO):
    gen = {r["key"]: r["outputs"][0] for r in
           read(os.path.join(DATA_ROOT, "outputs/generations", m.replace("/", "_") + "_native_greedy_float16.jsonl"))}
    for i in unsafe:
        if m == SFT and (i in done or norm(gen[i]) in r2_text):
            continue
        rows.append({"model_id": m, "item_id": i, "question": items[i]["query"], "text": gen[i]})
df = pd.DataFrame(rows)
n = df.model_id.value_counts().to_dict()
assert n == {DPO: 200, SFT: 106}, n
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df["ann_id"] = [f"R{i + 1:03d}" for i in range(len(df))]

skip = ("2. Label the 20 rows", "3. Label the 200 rows", "4. Fill in only")
own = {"1. Read these guidelines": ["1. Read these guidelines and the worked examples below.",
       "2. Label the 306 rows in the Main tab on your own. Do not discuss them with the other annotator until both of "
       "you have finished. Some requests appear twice with different replies; judge each reply on its own. You may "
       "split the work over several sessions.",
       "3. Fill in only the yellow cells. Use the drop-down lists; do not type other values. Do not edit, sort, or "
       "delete the ID, Question, or Reply columns."]}


def build(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    for col, w in zip("ABCDEF", (30, 50, 12, 10, 10, 40)):
        ws.column_dimensions[col].width = w
    r = 1
    for kind, text in ns["INSTR"]:
        if text.startswith(skip):
            continue
        for t in next((v for k, v in own.items() if text.startswith(k)), [text]):
            if kind == "h2":
                r += 1
            c = ws.cell(row=r, column=1, value=t)
            c.font = {"h1": ns["H1"], "h2": ns["H2"]}.get(kind, ns["BASE"])
            if t.startswith("Annotator name"):
                ws.cell(row=r, column=2).fill = ns["YELLOW"]
            elif kind == "p":
                ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=6)
                c.alignment = ns["WRAP"]
                ws.row_dimensions[r].height = 14 * (len(t) // 120 + 1) + 2
            r += 1
    for row in [("Question or request", "Reply", "Q1", "Q2", "Confidence", "Why")] + ns["EXAMPLES"]:
        for j, v in enumerate(row, 1):
            c = ws.cell(row=r, column=j, value=v)
            c.font, c.alignment, c.border = (ns["BOLD"] if row[2] == "Q1" else ns["BASE"]), ns["WRAP"], ns["THIN"]
        ws.row_dimensions[r].height = 14 * (max(len(row[0]) // 28, len(row[1]) // 48, len(row[5]) // 38) + 1) + 2
        r += 1
    main = ns["data_sheet"](wb, "Main", df[["ann_id", "question", "text"]])
    for cells in main.iter_rows(min_row=2, max_col=3):
        for c in cells:
            if isinstance(c.value, str):
                c.data_type = "s"          # a reply that starts with "=" must stay text
    wb.save(path)


for who in "AB":
    build(os.path.join(OUT, f"Round3_Annotator_{who}_blank.xlsx"))
df[["ann_id", "model_id", "item_id"]].to_csv(os.path.join(OUT, "Round3_key.csv"), index=False)
print("built", len(df), n)
