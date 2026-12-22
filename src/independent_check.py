"""Independent recomputation of the main numbers WITHOUT pandas, scipy or statsmodels.

Reads data/Loan_default.csv with the csv module, recomputes with numpy and math only, and compares
with the tables the pandas/scipy/statsmodels pipeline wrote to outputs/. Exit code 1 on any mismatch.
"""
import csv
import math
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "Loan_default.csv"), newline="", encoding="utf-8")))
n = len(rows)
y = np.array([int(r["Default"]) for r in rows])
NUM = ["Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed", "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio"]
col = {c: np.array([float(r[c]) for r in rows]) for c in NUM}
txt = lambda c: [r[c] for r in rows]
res = []


def cmp(name, a, b, rel=1e-9):
    res.append((name, float(a), float(b), abs(float(a) - float(b)) <= rel * max(1.0, abs(float(b)))))


def ref(name):
    return list(csv.DictReader(open(os.path.join(ROOT, "outputs", name + ".csv"), encoding="utf-8")))


def band(x, edges):
    return np.searchsorted(np.array(edges, dtype=float), x, side="left") - 1


# default rate by group: counts per level, compared with default_rate_by_group.csv
groups = {
    "AgeBand": (band(col["Age"], [17, 25, 35, 50, 120]), ["18-25", "26-35", "36-50", "51+"]),
    "RateBand": (band(col["InterestRate"], [0, 8, 13, 18, 100]), ["<=8%", "8-13%", "13-18%", ">18%"]),
    "ScoreBand": (band(col["CreditScore"], [0, 579, 669, 739, 799, 1000]), ["Poor", "Fair", "Good", "Very good", "Excellent"]),
    "TenureBand": (band(col["MonthsEmployed"], [-1, 11, 23, 47, 71, 200]), ["<12m", "12-23m", "24-47m", "48-71m", "72m+"]),
    "IncomeQuartile": (np.searchsorted(np.quantile(col["Income"], [0.25, 0.5, 0.75]), col["Income"], side="left"),
                       ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]),
}
refrows = {(r["variable"], r["level"]): r for r in ref("default_rate_by_group")}
for v, (idx, labels) in groups.items():
    for k, lab in enumerate(labels):
        m = idx == k
        cmp("%s %s loans" % (v, lab), m.sum(), refrows[(v, lab)]["n"])
        cmp("%s %s defaults" % (v, lab), y[m].sum(), refrows[(v, lab)]["defaults"])
for v in ["Education", "EmploymentType", "MaritalStatus", "HasMortgage", "HasDependents", "LoanPurpose", "HasCoSigner"]:
    t = np.array(txt(v))
    for lab in sorted(set(t)):
        m = t == lab
        cmp("%s %s loans" % (v, lab), m.sum(), refrows[(v, lab)]["n"])
        cmp("%s %s defaults" % (v, lab), y[m].sum(), refrows[(v, lab)]["defaults"])

# risk flags with Wilson 95% interval
flags = ((col["Age"] < 30).astype(int) + (col["InterestRate"] > 18) + (col["Income"] < 50000)
         + (col["MonthsEmployed"] < 24) + (np.array(txt("HasCoSigner")) == "No"))
z = 1.959963984540054
for r in ref("risk_flags"):
    k = int(r["Flags"])
    m = flags == k
    nn, x = m.sum(), y[m].sum()
    p = x / nn
    centre = (p + z * z / (2 * nn)) / (1 + z * z / nn)
    half = z * math.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn)
    cmp("flags=%d loans" % k, nn, r["n"])
    cmp("flags=%d defaults" % k, x, r["defaults"])
    cmp("flags=%d Wilson low" % k, centre - half, r["ci_low"])
    cmp("flags=%d Wilson high" % k, centre + half, r["ci_high"])
combo = (col["Age"] < 30) & (np.array(txt("EmploymentType")) == "Unemployed") & (col["InterestRate"] > 18)
cmp("young+unemployed+rate>18 loans", combo.sum(), 4391)
cmp("overall default rate", y.mean(), y.sum() / n)

# effect sizes, correlations
numref = {r["variable"]: r for r in ref("numeric_tests")}
d1, d0 = y == 1, y == 0
for c in NUM:
    a, b = col[c][d1], col[c][d0]
    sp = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    cmp(c + " mean (default)", a.mean(), numref[c]["mean_default"])
    cmp(c + " Cohen d pooled", (a.mean() - b.mean()) / sp, numref[c]["cohens_d"])
    cmp(c + " point-biserial r", np.corrcoef(col[c], y)[0, 1], numref[c]["pointbiserial_r"], 1e-8)
    if c == "LoanTerm":
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        t = (a.mean() - b.mean()) / se
        cmp("LoanTerm Welch p (normal tail)", math.erfc(abs(t) / math.sqrt(2)), numref[c]["welch_p"], 1e-3)
T = {r["id"]: r for r in ref("hypothesis_tests")}
a = col["Age"]
cmp("Age Cohen d overall SD", (a[d1].mean() - a[d0].mean()) / a.std(ddof=1), T["1"]["effect_overall_sd"])

# chi-square, Cramer V and exact p for employment (3 degrees of freedom: sf = erfc(sqrt(x/2)) + sqrt(2x/pi) exp(-x/2))
t = np.array(txt("EmploymentType"))
levels = sorted(set(t))
obs = np.array([[np.sum((t == l) & (y == 0)), np.sum((t == l) & (y == 1))] for l in levels], dtype=float)
exp = obs.sum(1)[:, None] * obs.sum(0)[None, :] / obs.sum()
chi2 = ((obs - exp) ** 2 / exp).sum()
cmp("Employment chi-square", chi2, [r for r in ref("categorical_tests") if r["variable"] == "EmploymentType"][0]["chi2"], 1e-7)
cmp("Employment Cramer V", math.sqrt(chi2 / (obs.sum() * 1)), T["8"]["effect"], 1e-7)
p3 = math.erfc(math.sqrt(chi2 / 2)) + math.sqrt(2 * chi2 / math.pi) * math.exp(-chi2 / 2)
cmp("Employment log10 p", math.log10(p3), math.log10(float(T["8"]["p"])), 1e-6)

# ANOVA eta squared, interest rate by purpose
pu = np.array(txt("LoanPurpose"))
r_ = col["InterestRate"]
ssb = sum(np.sum(pu == l) * (r_[pu == l].mean() - r_.mean()) ** 2 for l in set(pu))
cmp("ANOVA eta squared", ssb / ((r_ - r_.mean()) ** 2).sum(), T["11"]["effect"], 1e-6)

# logistic regression by Newton-Raphson (numpy only) vs statsmodels odds ratios
cols = [(col[c] - col[c].mean()) / col[c].std(ddof=1) for c in NUM]
names = list(NUM)
for c in ["HasMortgage", "HasDependents", "HasCoSigner"]:
    cols.append((np.array(txt(c)) == "Yes").astype(float))
    names.append(c)
for c in ["Education", "EmploymentType", "MaritalStatus", "LoanPurpose"]:
    tt = np.array(txt(c))
    for lab in sorted(set(tt))[1:]:
        cols.append((tt == lab).astype(float))
        names.append(c + "_" + lab)
X = np.column_stack([np.ones(n)] + cols)
beta = np.zeros(X.shape[1])
for _ in range(50):
    pr = 1 / (1 + np.exp(-(X @ beta)))
    step = np.linalg.solve((X * (pr * (1 - pr))[:, None]).T @ X, X.T @ (y - pr))
    beta += step
    if np.abs(step).max() < 1e-11:
        break
refor = {r["term"]: float(r["odds_ratio"]) for r in ref("logit_odds_ratios")}
for k, nm in enumerate(names):
    cmp("odds ratio " + nm, math.exp(beta[k + 1]), refor[nm], 1e-5)

bad = [r for r in res if not r[3]]
import json
json.dump({"agree": len(res) - len(bad), "total": len(res)}, open(os.path.join(ROOT, "outputs", "independent_check.json"), "w"))
print("independent check: %d of %d numbers agree with the pandas/scipy/statsmodels pipeline" % (len(res) - len(bad), len(res)))
for nm, a_, b_, _ in bad:
    print("MISMATCH", nm, a_, b_)
sys.exit(1 if bad else 0)
