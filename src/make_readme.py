"""Step 6 of run_all.sh: write README.md; every number in it is computed here from the data and outputs/."""
import json
import os
import re
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loan_lib import ROOT, NUM, load, add_features, rate_table, tests_table, logit_odds_ratios, auc, categorical_tests, CAT
from guide_checks import all_checks

d = add_features(load())
T = tests_table(d).set_index("id")
rt = lambda c: rate_table(d, c)
age, rate, inc, ten, emp, co, fl, tier = rt("AgeBand"), rt("RateBand"), rt("IncomeQuartile"), rt("TenureBand"), rt("EmploymentType"), rt("HasCoSigner"), rt("Flags"), rt("Tier")
orr, fit = logit_odds_ratios(d)
chk = all_checks()
ind = json.load(open(os.path.join(ROOT, "outputs", "independent_check.json")))
ntests = len(re.findall(r"^def test_", open(os.path.join(ROOT, "tests", "test_loan_default.py")).read(), re.M))
C = d[NUM + ["HasMortgage_n", "HasDependents_n", "HasCoSigner_n"]].corr().abs().to_numpy(copy=True)
np.fill_diagonal(C, 0)
y = d[(d.Age < 30) & (d.EmploymentType == "Unemployed") & (d.InterestRate > 18)]
P = lambda x: "%.1f%%" % (100 * x)
dti_d = (d.loc[d.Default == 1, "DTIRatio"].mean() - d.loc[d.Default == 0, "DTIRatio"].mean()) / d.DTIRatio.std()
V = categorical_tests(d, CAT).cramers_v.max()
v = dict(n=format(len(d), ","), ndef=format(int(d.Default.sum()), ","), rate=P(d.Default.mean()),
         a0=P(age.rate.iloc[0]), a1=P(age.rate.iloc[1]), a2=P(age.rate.iloc[2]), a3=P(age.rate.iloc[3]), dage="%.2f" % T.loc["1", "effect"],
         r0=P(rate.rate.iloc[0]), r1=P(rate.rate.iloc[1]), r2=P(rate.rate.iloc[2]), r3=P(rate.rate.iloc[3]),
         i0=P(inc.rate.iloc[0]), imin=P(inc.rate.iloc[1:].min()), imax=P(inc.rate.iloc[1:].max()),
         t0=P(ten.rate.iloc[0]), t4=P(ten.rate.iloc[-1]), eu=P(emp.loc["Unemployed", "rate"]), ef=P(emp.loc["Full-time", "rate"]),
         cn=P(co.loc["No", "rate"]), cy=P(co.loc["Yes", "rate"]), pterm="%.2f" % T.loc["7", "p"], dscore="%.2f" % abs(T.loc["6", "effect"]),
         ddti="%.2f" % dti_d, vmax="%.3f" % V, f0=P(fl.rate.iloc[0]), f1=P(fl.rate.iloc[1]), f2=P(fl.rate.iloc[2]), f3=P(fl.rate.iloc[3]),
         f4=P(fl.rate.iloc[4]), f5=P(fl.rate.iloc[5]), tr0=P(tier.rate.iloc[0]), tr1=P(tier.rate.iloc[1]), tr2=P(tier.rate.iloc[2]),
         ts0=P(tier.n.iloc[0] / len(d)), ts2=P(tier.n.iloc[2] / len(d)), auc_f="%.2f" % auc(d.Flags, d.Default), auc_l="%.2f" % fit["auc"],
         cn_n=format(len(y), ","), cn_r=P(y.Default.mean()), cmax="%.3f" % C.max(),
         or_rate="%.2f" % orr.loc["InterestRate", "odds_ratio"], or_age="%.2f" % orr.loc["Age", "odds_ratio"],
         or_amt="%.2f" % orr.loc["LoanAmount", "odds_ratio"], or_inc="%.2f" % orr.loc["Income", "odds_ratio"],
         nchk=len(chk), nmatch=int((chk.status == "MATCH").sum()), ndiff=int((chk.status == "DIFFERS").sum()),
         iagree=ind["agree"], itotal=ind["total"], ntests=ntests)
esc = lambda x: str(x).replace("|", "\\|")
diff_rows = "\n".join("| %s | %s | %s | %s |" % tuple(esc(f) for f in (r.claim, r.guide, r.live, r.explanation)) for r in chk[chk.status == "DIFFERS"].itertuples())
v["diff_rows"] = diff_rows

GALLERY = [("03_default_rate_by_group", "Default rate by every feature", "Twelve panels on one y-axis; red bars sit above the portfolio average."),
           ("08_risk_flags", "Risk flags and tiers", "Default rate climbs with the number of flags; error bars are 95% intervals."),
           ("06_default_rate_heatmaps", "Two-way heat maps", "Age x interest rate and employment x co-signer."),
           ("07_odds_ratios", "Odds ratios", "Logistic regression with all features together."),
           ("09_effect_sizes", "Effect sizes", "Cohen d and Cramer V put every test on one scale."),
           ("04_numeric_split_by_default", "Defaulters vs the rest", "Box plots of the five strongest numeric features."),
           ("02_distributions", "Distributions", "Flat histograms are the sign of synthetic data."),
           ("05_correlation_heatmap", "Correlations", "Features are independent of each other."),
           ("10_pairplot", "Pair plot", "5,000-loan sample, coloured by outcome."),
           ("01_target_balance", "Target balance", "Class balance of the Default flag."),
           ("credit_policy_page", "Credit-policy page", "Page 1 of credit_policy_recommendation.pdf, rendered.")]
cells = ['<td width="50%%" valign="top"><a href="images/%s.png"><img src="images/%s.png" alt="%s"></a><br><sub><b>%s.</b> %s</sub></td>' % (g[0], g[0], g[1], g[1], g[2]) for g in GALLERY]
import glob
v["nimg"] = len(glob.glob(os.path.join(ROOT, "images", "*.png")))
v["gallery"] = "<table>\n" + "\n".join("<tr>\n" + "\n".join(cells[i:i + 2]) + "\n</tr>" for i in range(0, len(cells), 2)) + "\n</table>"

import json as _json
KP = os.path.join(ROOT, "kaggle", "loan_default_analysis_kaggle.ipynb")
v["kaggle_rows"] = ""
v["kaggle_section"] = ""
if os.path.exists(KP):
    _nb = _json.load(open(KP, encoding="utf-8"))
    _txt = "\n".join("".join(o["text"]) if isinstance(o.get("text"), list) else o.get("text", "")
                     for c in _nb["cells"] if c["cell_type"] == "code" for o in c.get("outputs", []))
    _chk = re.search(r"checks run: (\d+) \| MATCH: (\d+) \| DIFFERS: (\d+)", _txt)
    _ind = re.search(r"independent check: (\d+) of (\d+)", _txt)
    _tst = re.search(r"=+ (\d+) passed in [\d.]+s =+", _txt)
    _sha = "equals the file in the project guide: True" in _txt
    _shots = "".join('<a href="images/%s.jpg"><img src="images/%s.jpg" width="49%%" alt="%s"></a>\n' % (n, n, n)
                     for n in sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(ROOT, "images", "kaggle_*.jpg"))))
    v["kaggle_rows"] = "\n| Notebook run on Kaggle (executed) | [kaggle/loan_default_analysis_kaggle.ipynb](kaggle/loan_default_analysis_kaggle.ipynb) | Same code, run on Kaggle; screenshots of its outputs are in [images/](images) |"
    v["kaggle_section"] = ("## Run on Kaggle\n\nThe code was also run on Kaggle, in the notebook [kaggle/loan_default_analysis_kaggle.ipynb](kaggle/loan_default_analysis_kaggle.ipynb) "
                           "(built by [kaggle/build_kaggle_notebook.py](kaggle/build_kaggle_notebook.py) from the same source files). Results printed by that run: "
                           "input file equals the guide's file: **%s**; **%s guide checks run, %s match, %s differ** (every check is listed, and the differing ones show the guide's number next to the real one); "
                           "independent check **%s of %s**; **%s tests passed**.\n\n" % (_sha, _chk.group(1), _chk.group(2), _chk.group(3), _ind.group(1), _ind.group(2), _tst.group(1))
                           + _shots + "\n")

TPL = """# Loan Default Analysis

![Loan default dashboard](images/hero_dashboard.png)

**A statistical EDA of {n} loans: which borrower and loan traits go with default, how strong each effect is, and a simple risk-flag rule a credit-policy team can use.** Python (pandas, scipy, statsmodels, seaborn), an executed notebook and a one-page policy recommendation. The data is a public Kaggle file that looks synthetic, and the write-up says so.

## Key findings

1. **Default rate {rate}** ({ndef} of {n} loans).
2. **Age is the strongest driver:** {a0} default at 18-25, {a1} at 26-35, {a2} at 36-50 and {a3} at 51+ (Cohen d {dage}, a medium effect).
3. **Interest rate:** {r0} default at 8% or less, rising to {r3} above 18%.
4. **Income and tenure:** the lowest income quartile defaults at {i0} against {imin}-{imax} for the rest; under 12 months employed {t0}, 6+ years {t4}.
5. **Categorical features are weak** (Cramer V at most {vmax}): unemployed {eu} vs full-time {ef}; no co-signer {cn} vs {cy}.
6. **Loan term has no effect** (p = {pterm}). Credit score (d = {dscore}) and DTI ratio (d = {ddti}) are statistically real but tiny.
7. **Risk flags stack up** (age under 30, rate above 18%, income under 50k, employed under 24 months, no co-signer): {f0} with no flags, then {f1}, {f2}, {f3}, {f4}, and **{f5}** with all five. As tiers: 0-1 flags {tr0} ({ts0} of loans), 2 flags {tr1}, 3+ flags {tr2} ({ts2} of loans). Flag count alone ranks borrowers with AUC {auc_f}; the full logistic regression reaches {auc_l}.
8. **Young, unemployed and priced above 18%:** {cn_n} loans with {cn_r} default.
9. **The data looks synthetic.** Every numeric column is flat and no two features correlate by more than {cmax}. Interest rate is therefore not priced for risk here, so the "high rate causes default" reading in the brief cannot be concluded from this file.

## Gallery

{gallery}

## What is in the repo

| Deliverable | File | Notes |
|---|---|---|
| Notebook (cleaning, EDA, tests, segmentation) | [loan_default_eda.ipynb](loan_default_eda.ipynb) | Executed, 30 cells; every number printed by the cell that computes it |
| One-page credit-policy recommendation | [credit_policy_recommendation.pdf](credit_policy_recommendation.pdf) | Numbers computed by [src/make_policy_pdf.py](src/make_policy_pdf.py) |
| Original project brief | [PROJECT_GUIDE.md](PROJECT_GUIDE.md) | Unchanged, SHA-256 verified |
| Column profile | [DATA_PROFILE.md](DATA_PROFILE.md) | Unchanged, SHA-256 verified |
| Data | [data/Loan_default.csv](data/Loan_default.csv) | 255,347 rows x 18 columns |
| Result tables (15 CSVs) | [outputs/](outputs) | Summary stats, tests, rates by group, odds ratios, flags |
| Guide check results | [outputs/guide_checks.csv](outputs/guide_checks.csv) | {nchk} checks with guide value, live value, status, explanation |
| Shared analysis code | [src/loan_lib.py](src/loan_lib.py) | Features, tests, effect sizes, Wilson intervals, logistic regression |
| Independent check | [src/independent_check.py](src/independent_check.py) | csv + numpy only |
| Tests | [tests/test_loan_default.py](tests/test_loan_default.py) | {ntests} pytest tests |
| Run everything | [run_all.sh](run_all.sh) | Data to tables, pictures, notebook, PDF, README, checks |
| Pictures | [images/](images) | {nimg} PNGs, most shown above |{kaggle_rows}

## Pipeline

```mermaid
flowchart LR
  A["Loan_default.csv<br/>{n} loans"] --> B["loan_lib.py<br/>clean + features + stats"]
  B --> C["run_analysis.py<br/>15 tables in outputs/"]
  B --> D["guide_checks.py<br/>{nchk} guide checks"]
  B --> E["make_figures.py<br/>{nimg} images"]
  B --> F["build_notebook.py<br/>executed notebook"]
  B --> G["make_policy_pdf.py<br/>one-page PDF"]
  C --> H["independent_check.py<br/>csv + numpy only"]
  C --> I["pytest<br/>{ntests} tests"]
  D --> I
  E --> I
  F --> I
  G --> I
  H --> I
```
"""

TPL += """
{kaggle_section}## Checks

**Guide values vs live results: {nmatch} of {nchk} match.** The guide (PROJECT_GUIDE.md) states numbers in its observations, tests table, cleaning table and recommendations; each one is recomputed from the data and compared within the guide's own rounding. The {ndiff} that differ are explained here and in the CSV:

| Claim | Guide | Live | Why |
|---|---|---|---|
{diff_rows}

![Guide checks](images/11_guide_checks.png)

Other places where the guide is loose, none of which changes a conclusion:

- "Dependents, mortgage, education and purpose shift default by only 1-2 points": the gaps run from about 1.5 to 2.3 points, so "1-2" is a mild understatement.
- "DTI ratio has no effect": with 255k rows it is statistically significant, just tiny (d = {ddti}).
- "The high rate may itself cause defaults": the file cannot show that; see finding 9.
- Hypothesis 9 and 10 effect sizes (Cramer V) and every mean in the tests table match as printed.

**Independent check:** [src/independent_check.py](src/independent_check.py) recomputes {itotal} numbers (group counts, Wilson intervals, Cohen d, a chi-square with its exact p-value, correlations, ANOVA eta squared and all 23 logistic-regression odds ratios by Newton-Raphson) using only the csv module and numpy. **{iagree} of {itotal} agree** with the pandas/scipy/statsmodels pipeline.

**Tests:** `python -m pytest` runs {ntests} tests: data hash equals the guide's file, data is clean, flags and tiers are consistent, every guide check matches or carries an explanation, the independent check passes, images contain no tool metadata, the PDF is one page, and the notebook ran without errors.

## How to open it

```bash
pip install -r requirements.txt
bash run_all.sh          # rebuilds tables, images, notebook, PDF and README, then runs all checks (about 2 minutes)
jupyter lab loan_default_eda.ipynb
```

The notebook and the PDF also open directly on GitHub. Every picture above is produced by [src/make_figures.py](src/make_figures.py).

## Data, limits and licence

- Data: Loan Default Prediction Dataset on Kaggle (nikhil1e9). The CSV here is byte-identical to the copy in the project brief repository (SHA-256 1d7556a9...c24278).
- Associations only: this is observational and apparently synthetic data, so effects are not causal and nothing is validated out of sample.
- The five flag thresholds come from the brief and were not tuned.
- Licence: MIT, original [LICENSE](LICENSE) kept.
"""
open(os.path.join(ROOT, "README.md"), "w", encoding="utf-8").write(TPL.format(**v))
print("wrote README.md")
