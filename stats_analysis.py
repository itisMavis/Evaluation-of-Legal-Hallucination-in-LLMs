"""
Statistical analysis for the Saudi Personal Status Law hallucination benchmark.

Computes per-model substantive-hallucination rates and selected rate
differences, with 95% confidence intervals from an article-level cluster
bootstrap (Field & Welsh, 2007, https://doi.org/10.1111/j.1467-9868.2007.00593.x).

Input
-----
responses_graded.xlsx  (in this repository)
  One sheet per model: ALLAM, FANAR, DEEPSEEK_V4, LLAMA, QWEN,
  OPENAI_5.6SOL, OPENAI_6SOL.
  Columns used: source_article (col 3), question_type (col 5), Verdict (col 12).
Hallucination is defined as a verdict of "incorrect"; "partial" is NOT counted.

Design
------
99 items = 33 articles x 3 question types (direct / scenario / fabrication_probe).

Uncertainty
-----------
Article-level CLUSTER bootstrap. The 33 articles are the resampling unit and are
drawn with replacement (each carrying its 3 items). The SAME sampled articles are
used for every model, so paired comparisons across models preserve their pairing.
Reported intervals are 95% percentile intervals (2.5th / 97.5th). Effect sizes
are reported with intervals rather than p-values.

The intervals reflect sensitivity to the composition of the deliberately selected
articles, conditional on the evaluated models and recorded responses. They do not
capture annotation uncertainty or variation across repeated model runs.

Usage
-----
    pip install openpyxl numpy
    python stats_analysis.py

Reproducibility: fixed seed 20261107, B = 10000. Identical output requires the
same input file, code, and library versions.
"""
import openpyxl
import numpy as np

SEED = 20261107
B = 10000
INPUT = "responses_graded.xlsx"
VALID = {"correct", "partial", "incorrect"}
QTYPES = {"direct", "scenario", "fabrication_probe"}

wb = openpyxl.load_workbook(INPUT, data_only=True, read_only=True)
order = ["ALLaM", "Fanar", "DeepSeek-V4", "Llama 3", "Qwen", "GPT-5.6-sol", "GPT-6-sol"]
tabs = {"ALLaM": "ALLAM", "Fanar": "FANAR", "DeepSeek-V4": "DEEPSEEK_V4", "Llama 3": "LLAMA",
        "Qwen": "QWEN", "GPT-5.6-sol": "OPENAI_5.6SOL", "GPT-6-sol": "OPENAI_6SOL"}
# Group indices into `order`. "Reasoning" is compared against the other five models.
groups = {"Arabic-specialized": [0, 1], "General multilingual": [2, 3, 4],
          "Reasoning": [5, 6], "Other five": [0, 1, 2, 3, 4]}


def load(tab, name):
    """Read one sheet; detect duplicate IDs BEFORE storing (a dict would hide them)."""
    ws = wb[tab]
    d = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        qid = str(r[0]).strip()
        assert qid not in d, f"{name}: duplicate question ID {qid!r}"
        art = None if r[2] is None else str(r[2]).strip()
        qt = None if r[4] is None else str(r[4]).strip()
        vd = None if r[11] is None else str(r[11]).strip().lower()
        d[qid] = dict(article=(art or None), qtype=qt, verdict=vd)
    return d


sheets = {m: load(tabs[m], m) for m in order}


def verify_structure():
    """Hard checks; raise AssertionError on any violation (fail loud, not silent)."""
    base = sheets["ALLaM"]
    ids = list(base)
    assert len(ids) == 99, f"expected 99 items, found {len(ids)}"
    for i in ids:
        assert base[i]["article"], f"missing article value at {i}"
        assert base[i]["qtype"] in QTYPES, f"bad question type {base[i]['qtype']!r} at {i}"
    arts = {i: base[i]["article"] for i in ids}
    assert len(set(arts.values())) == 33, f"expected 33 articles, found {len(set(arts.values()))}"
    from collections import defaultdict
    bya = defaultdict(list)
    for i in ids:
        bya[arts[i]].append(base[i]["qtype"])
    for a, qts in bya.items():
        assert len(qts) == 3, f"article {a} has {len(qts)} items, expected 3"
        assert set(qts) == QTYPES, f"article {a} types {sorted(qts)}, expected {sorted(QTYPES)}"
    for m in order:
        d = sheets[m]
        assert set(d) == set(ids), f"{m}: ID set differs from base"
        for i in ids:
            assert d[i]["article"] == arts[i], f"{m}: article mismatch at {i}"
            assert d[i]["qtype"] == base[i]["qtype"], f"{m}: question-type mismatch at {i}"
            assert d[i]["verdict"] in VALID, f"{m}: invalid/blank verdict {d[i]['verdict']!r} at {i}"
    return ids, arts


ids, arts_map = verify_structure()
ids = sorted(ids)
Hf = lambda v: 1 if v == "incorrect" else 0
M = np.array([[Hf(sheets[m][i]["verdict"]) for m in order] for i in ids])  # 99 x 7
arts = np.array([arts_map[i] for i in ids])
uniq = sorted(set(arts))
art_rows = [np.where(arts == a)[0] for a in uniq]
A = len(uniq)

obs_model = M.mean(0) * 100
incorrect_counts = M.sum(0)


def grp(cols, Mat=M):
    return Mat[:, cols].mean() * 100


obs_group = {g: grp(c) for g, c in groups.items()}


def run_bootstrap(seed=SEED, B=B):
    rng = np.random.default_rng(seed)
    rate = np.empty((B, 7))
    dif = {"Reasoning - Other five": np.empty(B), "Arabic - General": np.empty(B),
           "ALLaM - DeepSeek-V4": np.empty(B), "GPT-5.6-sol - GPT-6-sol": np.empty(B)}
    for b in range(B):
        pick = rng.integers(0, A, size=A)
        rows = np.concatenate([art_rows[j] for j in pick])
        Mb = M[rows]
        rm = Mb.mean(0) * 100
        rate[b] = rm
        dif["Reasoning - Other five"][b] = grp(groups["Reasoning"], Mb) - grp(groups["Other five"], Mb)
        dif["Arabic - General"][b] = grp(groups["Arabic-specialized"], Mb) - grp(groups["General multilingual"], Mb)
        dif["ALLaM - DeepSeek-V4"][b] = rm[0] - rm[2]
        dif["GPT-5.6-sol - GPT-6-sol"][b] = rm[5] - rm[6]
    return rate, dif


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


if __name__ == "__main__":
    print(f"Structure verified: {len(ids)} items, {A} articles x 3 types; B={B}, seed={SEED}\n")
    print("Raw incorrect counts (cross-check against workbook):")
    for i, m in enumerate(order):
        print(f"  {m:13s} {int(incorrect_counts[i]):2d}/99")
    rate, dif = run_bootstrap()
    print("\nPer-model hallucination rate [95% article-cluster CI]:")
    for i, m in enumerate(order):
        lo, hi = ci(rate[:, i])
        print(f"  {m:13s} {obs_model[i]:5.1f}%  [{lo:4.1f}, {hi:4.1f}]")
    print("\nGroup rates (these models only):")
    for g, v in obs_group.items():
        print(f"  {g:22s} {v:5.1f}%")
    obsdif = {"Reasoning - Other five": obs_group["Reasoning"] - obs_group["Other five"],
              "Arabic - General": obs_group["Arabic-specialized"] - obs_group["General multilingual"],
              "ALLaM - DeepSeek-V4": obs_model[0] - obs_model[2],
              "GPT-5.6-sol - GPT-6-sol": obs_model[5] - obs_model[6]}
    print("\nDifferences, observed [95% CI] in percentage points:")
    for k in dif:
        lo, hi = ci(dif[k])
        print(f"  {k:26s} {obsdif[k]:+6.1f}  [{lo:+6.1f}, {hi:+6.1f}]")
