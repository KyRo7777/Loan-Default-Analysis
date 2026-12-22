"""Build kaggle/loan_default_kaggle.ipynb: one notebook that rebuilds the whole project on Kaggle from the repo's own source files."""
import os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = "/kaggle/working/loan"
GUIDE_SHA = "1d7556a9071e7f9e872dc05a0cad174229fb1164b1cf3470ad35eed195c24278"
cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))


def writefile(rel):
    body = open(os.path.join(ROOT, rel), encoding="utf-8").read()
    code("%%writefile " + W + "/" + rel + "\n" + body.rstrip("\n"))


md("""
# Loan Default Analysis: run on Kaggle
This notebook rebuilds the whole project on Kaggle from the same source files as the GitHub repo
(`KyRo7777/Loan-Default-Analysis`): the analysis, all 134 guide checks, the independent csv + numpy cross-check,
the pictures, the policy PDF and the pytest suite. Input: the Kaggle dataset *Loan Default Prediction Dataset* (nikhil1e9).
Cells 1-3 set up, the `%%writefile` cells write the project files, and the numbered sections run and show every result.
""")
code("""
import os, glob, hashlib, shutil, subprocess, sys, importlib
W = "%s"
for d in ("data", "src", "tests", "outputs", "images"):
    os.makedirs(W + "/" + d, exist_ok=True)
hits = sorted(glob.glob("/kaggle/input/**/Loan_default.csv", recursive=True))
assert hits, "Add the dataset 'Loan Default Prediction Dataset' (nikhil1e9) as notebook input first"
shutil.copy(hits[0], W + "/data/Loan_default.csv")
sha = hashlib.sha256(open(W + "/data/Loan_default.csv", "rb").read()).hexdigest()
print("input file:", hits[0])
print("sha256    :", sha)
print("equals the file in the project guide:", sha == "%s")
""" % (W, GUIDE_SHA))
code("""
missing = [m for m in ("reportlab", "pypdfium2", "nbclient", "seaborn", "statsmodels", "pytest") if importlib.util.find_spec(m) is None]
print("missing packages:", missing)
if missing:
    print(subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + missing, capture_output=True, text=True).stdout[-500:])
""")
for rel in ["PROJECT_GUIDE.md", "DATA_PROFILE.md", "LICENSE", "requirements.txt", "run_all.sh", "src/loan_lib.py", "src/guide_checks.py", "src/run_analysis.py",
            "src/make_figures.py", "src/build_notebook.py", "src/make_policy_pdf.py", "src/render_policy_preview.py",
            "src/independent_check.py", "src/make_readme.py", "tests/test_loan_default.py"]:
    writefile(rel)
md("## 1. Run the pipeline steps, in the order of run_all.sh")
code("""
def sh(cmd):
    r = subprocess.run(cmd, shell=True, cwd="%s", capture_output=True, text=True)
    print(r.stdout[-3000:] + r.stderr[-1500:])
    assert r.returncode == 0, "step failed: " + cmd
sh("python src/run_analysis.py")
""" % W)
code("""sh("python src/guide_checks.py")""")
code("""sh("python src/make_figures.py")""")
code("""sh("python src/build_notebook.py")""")
code("""sh("python src/make_policy_pdf.py && python src/render_policy_preview.py")""")
code("""sh("python src/independent_check.py")""")
code("""sh("python src/make_readme.py")""")
md("## 2. All 134 guide checks, every one shown")
code("""
import pandas as pd
from IPython.display import display, Image
sys.path.insert(0, "%s/src")
import guide_checks
chk = guide_checks.all_checks()
pd.set_option("display.max_rows", None, "display.max_colwidth", 90, "display.width", 250)
print("checks run:", len(chk), "| MATCH:", int((chk.status == "MATCH").sum()), "| DIFFERS:", int((chk.status == "DIFFERS").sum()))
display(chk[["id", "section", "claim", "guide", "live", "tolerance", "status"]])
""" % W)
md("### The checks that differ: the guide's number next to the real number, and why (nothing was changed to force a match)")
code("""
diff = chk[chk.status == "DIFFERS"][["id", "claim", "guide", "live", "explanation"]]
for r in diff.itertuples():
    print("#%d  %s\\n    guide: %s   live: %s\\n    why: %s\\n" % (r.id, r.claim, r.guide, r.live, r.explanation))
""")
md("## 3. Key result tables")
code("""
import loan_lib as L
d = L.add_features(L.load(W + "/data/Loan_default.csv"))
print("Hypothesis tests (alpha = 0.05):")
display(L.tests_table(d).drop(columns=["hypothesis"]))
print("Default rate by number of risk flags, Wilson 95% CI:")
display(L.rate_table(d, "Flags"))
print("Risk tiers:")
display(L.rate_table(d, "Tier"))
orr, fit = L.logit_odds_ratios(d)
print("Logit fit:", fit)
display(orr.sort_values("odds_ratio"))
""")
md("## 4. Pictures built on Kaggle")
code("""
for n in ["hero_dashboard", "03_default_rate_by_group", "08_risk_flags", "06_default_rate_heatmaps", "07_odds_ratios", "09_effect_sizes",
          "04_numeric_split_by_default", "02_distributions", "05_correlation_heatmap", "10_pairplot", "01_target_balance", "11_guide_checks", "credit_policy_page"]:
    print(n); display(Image(W + "/images/" + n + ".png", width=900))
""")
md("## 5. Independent cross-check (csv module + numpy only) and the pytest suite")
code("""sh("python src/independent_check.py")""")
code("""sh("python -m pytest -v -p no:cacheprovider")""")
md("## 6. Executed notebook built inside this run, and files produced")
code("""
import json
nb = json.load(open(W + "/loan_default_eda.ipynb"))
print("inner notebook cells:", len(nb["cells"]), "| code cells with an error output:",
      sum(any(o["output_type"] == "error" for o in c.get("outputs", [])) for c in nb["cells"] if c["cell_type"] == "code"))
print(sorted(os.listdir(W + "/outputs")))
print(sorted(os.listdir(W + "/images")))
""")
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}, "authors": [{"name": "KyRo7777"}]}
nbf.write(nb, os.path.join(ROOT, "kaggle", "loan_default_kaggle.ipynb"))
print("wrote kaggle/loan_default_kaggle.ipynb with", len(cells), "cells")
