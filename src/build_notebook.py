"""Step 4 of run_all.sh: build loan_default_eda.ipynb and execute it so every output is live."""
import os
import nbformat as nbf
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    cells.append(nbf.v4.new_code_cell(t.strip()))


md("""
# Loan Default Analysis: statistical EDA on 255k loans
Cleaning, EDA, hypothesis tests with effect sizes, odds ratios and a risk-flag segmentation.
Every number below is computed in the cell that prints it, from `data/Loan_default.csv`.
Shared code is in `src/loan_lib.py`. Run from the repo root: `jupyter nbconvert --execute loan_default_eda.ipynb`.
""")
code("""
import os, sys, inspect
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import loan_lib as L
pd.options.display.float_format = "{:,.4f}".format
pd.options.display.width = 200
sns.set_theme(style="whitegrid")
BLUE, RED = "#2E6F9E", "#D1495B"
""")
md("## 1. Load and clean (guide section 3)")
code("""
raw = L.load()
raw.info()
raw.head()
""")
code("""
d = L.add_features(raw)                       # drops LoanID, adds bands, flags, EMI, Yes/No codes
iqr = L.summary_table(d)
shares = pd.concat({c: raw[c].value_counts(normalize=True) * 100 for c in L.CAT})
pd.DataFrame([
    ["1 Shape", f"{raw.shape[0]:,} rows x {raw.shape[1]} columns"],
    ["2 Missing values", int(raw.isna().sum().sum())],
    ["3 Duplicate rows", int(raw.duplicated().sum())],
    ["3 LoanID unique", bool(raw.LoanID.is_unique)],
    ["4 Age range", f"{raw.Age.min()} to {raw.Age.max()}"],
    ["4 CreditScore range", f"{raw.CreditScore.min()} to {raw.CreditScore.max()}"],
    ["4 DTIRatio range", f"{raw.DTIRatio.min()} to {raw.DTIRatio.max()}"],
    ["5 IQR outliers, all numeric columns", int(iqr.iqr_outliers.sum())],
    ["5 Largest absolute skew", f"{iqr['skew'].abs().max():.4f}"],
    ["6 Smallest / largest category share, %", f"{shares.min():.1f} / {shares.max():.1f}"],
], columns=["Check", "Live result"])
""")
code("""
print(inspect.getsource(L.add_features))
d[["Age", "AgeBand", "Income", "IncomeQuartile", "CreditScore", "ScoreBand", "InterestRate", "RateBand",
   "MonthsEmployed", "TenureBand", "LoanToIncome", "EMI", "Flags", "Tier"]].head()
""")
code("""
print(f"Excess kurtosis of the nine numeric columns runs from {iqr['kurtosis'].min():.2f} to {iqr['kurtosis'].max():.2f};")
print("a perfectly uniform distribution has -1.2. Skew is ~0 everywhere, so the data looks synthetic.")
iqr
""")
md("## 2. Univariate EDA")
code("""
n1 = int(d.Default.sum()); n0 = len(d) - n1
print(f"Default rate {d.Default.mean():.2%}  ({n1:,} of {len(d):,} loans)")
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(["No default", "Default"], [n0, n1], color=[BLUE, RED]); ax.set_title("Target balance")
plt.show()
fig2, axes2 = plt.subplots(3, 3, figsize=(13, 8))
for ax, c in zip(axes2.ravel(), L.NUM):
    ax.hist(d[c], bins=L.hist_bins(d[c], c), color=BLUE, edgecolor="white", linewidth=0.3)
    ax.set_title(f"{c} (skew {d[c].skew():.2f})", fontsize=10)
plt.tight_layout(); plt.show()
""")
code("""
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for ax, c in zip(axes.ravel(), L.CAT):
    d[c].value_counts().sort_index().plot.barh(ax=ax, color=BLUE); ax.set_title(c, fontsize=10); ax.set_ylabel("")
axes.ravel()[-1].axis("off")
plt.tight_layout(); plt.show()
""")
md("## 3. Bivariate EDA: feature vs Default")
code("""
base = d.Default.mean()
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, c in zip(axes.ravel(), L.BANDS + L.CAT):
    t = L.rate_table(d, c)
    ax.bar(range(len(t)), t.rate * 100, color=[RED if r > base else BLUE for r in t.rate])
    ax.axhline(base * 100, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(t))); ax.set_xticklabels([str(i) for i in t.index], fontsize=7, rotation=20)
    ax.set_title(c, fontsize=10); ax.set_ylim(0, 24)
plt.tight_layout(); plt.show()
pd.concat({c: L.rate_table(d, c) for c in L.BANDS + L.CAT}).round(4)
""")
code("""
nt = L.numeric_tests(d)
fig, axes = plt.subplots(1, 5, figsize=(16, 3.8))
for ax, c in zip(axes, ["Age", "Income", "InterestRate", "MonthsEmployed", "LoanAmount"]):
    sns.boxplot(data=d, x="Default", y=c, hue="Default", palette={0: BLUE, 1: RED}, showfliers=False, legend=False, ax=ax)
plt.tight_layout(); plt.show()
nt
""")
code("""
cols = L.NUM + ["HasMortgage_n", "HasDependents_n", "HasCoSigner_n", "Default"]
corr = d[cols].corr()
print("Point-biserial correlation with Default:")
print(corr["Default"].drop("Default").sort_values().round(4).to_string())
plt.figure(figsize=(9, 7)); sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-0.2, vmax=0.2, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.show()
""")
md("## 4. Multivariate EDA")
code("""
h1 = d.pivot_table(index="AgeBand", columns="RateBand", values="Default", aggfunc="mean", observed=True) * 100
h2 = d.pivot_table(index="EmploymentType", columns="HasCoSigner", values="Default", aggfunc="mean", observed=True) * 100
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.heatmap(h1, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[0]); sns.heatmap(h2, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1])
plt.tight_layout(); plt.show()
""")
code("""
s = d.sample(5000, random_state=42)
sns.pairplot(s, vars=["Age", "Income", "InterestRate", "MonthsEmployed", "LoanAmount"], hue="Default",
             palette={0: BLUE, 1: RED}, diag_kind="kde", height=1.8, plot_kws=dict(s=5, alpha=0.35, linewidth=0))
plt.show()
""")
code("""
orr, fit = L.logit_odds_ratios(d)
print(f"statsmodels Logit on {fit['n']:,} loans: pseudo R2 {fit['pseudo_r2']:.3f}, in-sample AUC {fit['auc']:.3f}")
print("Numeric columns are standardised, so their odds ratio is per +1 SD.")
orr.sort_values("odds_ratio")
""")
md("## 5. Hypothesis tests (guide section 5), alpha = 0.05")
code("""
T = L.tests_table(d)
T[["id", "hypothesis", "test", "value_a", "value_b", "p", "effect_name", "effect", "effect_overall_sd", "decision"]]
""")
code("""
print("Chi-square and Cramer V for every categorical feature and band:")
L.categorical_tests(d)
""")
code("""
print("One-way ANOVA, interest rate by loan purpose:", {k: round(float(v), 5) for k, v in L.anova_rate_by_purpose(d).items()})
""")
md("## 6. Segmentation: risk flags")
code("""
print("Flags: age < 30, rate > 18%, income < 50k, employed < 24 months, no co-signer")
print("Default rate by number of flags, with Wilson 95% confidence interval (proportion_confint):")
L.rate_table(d, "Flags")
""")
code("""
print("Three risk tiers:")
L.rate_table(d, "Tier")
""")
code("""
y = d[(d.Age < 30) & (d.EmploymentType == "Unemployed") & (d.InterestRate > 18)]
print(f"Age < 30, unemployed, rate > 18%: {len(y):,} loans, default rate {y.Default.mean():.1%}")
print(f"Flag-count score on its own: AUC {L.auc(d.Flags, d.Default):.3f}")
""")
md("## 7. Guide check values vs live results")
code("""
from guide_checks import all_checks
chk = all_checks()
print(chk.status.value_counts().to_string())
chk[chk.status == "DIFFERS"][["id", "section", "claim", "guide", "live", "explanation"]]
""")
md("## 8. Policy reading")
code("""
tiers = L.rate_table(d, "Tier")
fl = L.rate_table(d, "Flags")
hi = L.rate_table(d, "RateBand")
for name, r in tiers.iterrows():
    print(f"{name}: {int(r.n):,} loans, default {r.rate:.1%} (95% CI {r.ci_low:.1%} to {r.ci_high:.1%})")
print(f"Loans priced above 18% default at {hi.loc['>18%', 'rate']:.1%} vs {hi.loc['<=8%', 'rate']:.1%} at 8% or less.")
print("Caveat: this is an association in what looks like synthetic data, not proof that high rates cause default.")
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}, "authors": [{"name": "KyRo7777"}]}
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": ROOT}}).execute()
nbf.write(nb, os.path.join(ROOT, "loan_default_eda.ipynb"))
print("wrote loan_default_eda.ipynb with", len(cells), "cells")
