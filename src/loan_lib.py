"""Shared analysis code for the Loan Default project.

Everything reported anywhere in the repo (notebook, charts, PDF, README numbers,
tests) is computed here from data/Loan_default.csv. No number is typed in by hand.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "Loan_default.csv")
NUM = ["Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed",
       "NumCreditLines", "InterestRate", "LoanTerm", "DTIRatio"]
CAT = ["Education", "EmploymentType", "MaritalStatus", "HasMortgage",
       "HasDependents", "LoanPurpose", "HasCoSigner"]
YESNO = ["HasMortgage", "HasDependents", "HasCoSigner"]
BANDS = ["AgeBand", "IncomeQuartile", "ScoreBand", "RateBand", "TenureBand"]
FLAG_COLS = ["Flag_Age_lt_30", "Flag_Rate_gt_18", "Flag_Income_lt_50k",
             "Flag_Tenure_lt_24m", "Flag_No_CoSigner"]


def load(path=DATA):
    return pd.read_csv(path)


def add_features(raw):
    """Cleaning step 7-9 of the guide: encode Yes/No, derive bands, drop LoanID."""
    d = raw.drop(columns=["LoanID"]).copy()
    d["AgeBand"] = pd.cut(d.Age, [17, 25, 35, 50, 120],
                          labels=["18-25", "26-35", "36-50", "51+"])
    d["IncomeQuartile"] = pd.qcut(d.Income, 4,
                                  labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    d["ScoreBand"] = pd.cut(d.CreditScore, [0, 579, 669, 739, 799, 1000],
                            labels=["Poor", "Fair", "Good", "Very good", "Excellent"])
    d["RateBand"] = pd.cut(d.InterestRate, [0, 8, 13, 18, 100],
                           labels=["<=8%", "8-13%", "13-18%", ">18%"])
    d["TenureBand"] = pd.cut(d.MonthsEmployed, [-1, 11, 23, 47, 71, 200],
                             labels=["<12m", "12-23m", "24-47m", "48-71m", "72m+"])
    d["LoanToIncome"] = d.LoanAmount / d.Income
    r = d.InterestRate / 1200.0
    d["EMI"] = d.LoanAmount * r * (1 + r) ** d.LoanTerm / ((1 + r) ** d.LoanTerm - 1)
    for c in YESNO:
        d[c + "_n"] = d[c].map({"Yes": 1, "No": 0})
    d["Flag_Age_lt_30"] = (d.Age < 30).astype(int)
    d["Flag_Rate_gt_18"] = (d.InterestRate > 18).astype(int)
    d["Flag_Income_lt_50k"] = (d.Income < 50000).astype(int)
    d["Flag_Tenure_lt_24m"] = (d.MonthsEmployed < 24).astype(int)
    d["Flag_No_CoSigner"] = (d.HasCoSigner == "No").astype(int)
    d["Flags"] = d[FLAG_COLS].sum(axis=1)
    d["Tier"] = pd.cut(d.Flags, [-1, 1, 2, 5],
                       labels=["0-1 flags: auto-approve", "2 flags: standard review",
                               "3+ flags: manual / co-signer"])
    return d


def rate_table(d, col):
    """Default count, rate and Wilson 95% CI per level of a column."""
    g = d.groupby(col, observed=True).Default.agg(["size", "sum", "mean"])
    g.columns = ["n", "defaults", "rate"]
    lo, hi = proportion_confint(g.defaults, g.n, alpha=0.05, method="wilson")
    g["ci_low"], g["ci_high"] = lo, hi
    return g


def cohens_d(a, b):
    """(mean a - mean b) / pooled SD."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp


def cramers_v(ct):
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))


def numeric_tests(d):
    """Defaulters vs non-defaulters for every numeric column."""
    rows = []
    for c in NUM:
        a, b = d.loc[d.Default == 1, c], d.loc[d.Default == 0, c]
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        wt = stats.ttest_ind(a, b, equal_var=False)
        rows.append(dict(variable=c, mean_default=a.mean(), mean_nodefault=b.mean(),
                         median_default=a.median(), median_nodefault=b.median(),
                         cohens_d=cohens_d(a, b), mw_p=mw.pvalue, welch_p=wt.pvalue,
                         pointbiserial_r=stats.pointbiserialr(d.Default, d[c])[0]))
    return pd.DataFrame(rows)


def categorical_tests(d, cols=None):
    rows = []
    for c in (cols or CAT + BANDS):
        ct = pd.crosstab(d[c], d.Default)
        chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
        t = rate_table(d, c)
        rows.append(dict(variable=c, levels=len(ct), chi2=chi2, dof=dof, p=p,
                         cramers_v=cramers_v(ct), min_rate=t.rate.min(),
                         max_rate=t.rate.max(),
                         min_level=str(t.rate.idxmin()), max_level=str(t.rate.idxmax())))
    return pd.DataFrame(rows)


def summary_table(d):
    rows = []
    for c in NUM:
        x = d[c]
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        out = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
        rows.append(dict(variable=c, mean=x.mean(), median=x.median(), std=x.std(),
                         min=x.min(), max=x.max(), skew=stats.skew(x),
                         kurtosis=stats.kurtosis(x), iqr_outliers=out))
    return pd.DataFrame(rows)


def anova_rate_by_purpose(d):
    groups = [g.InterestRate.values for _, g in d.groupby("LoanPurpose")]
    f, p = stats.f_oneway(*groups)
    allv = d.InterestRate.values
    ssb = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    sst = ((allv - allv.mean()) ** 2).sum()
    means = d.groupby("LoanPurpose").InterestRate.mean()
    return dict(F=f, p=p, eta2=ssb / sst, min_mean=means.min(), max_mean=means.max())


def logit_odds_ratios(d):
    """statsmodels Logit with all features; numerics standardised (OR per +1 SD)."""
    X = d[NUM].copy()
    X = (X - X.mean()) / X.std()
    for c in YESNO:
        X[c] = d[c + "_n"]
    X = pd.concat([X, pd.get_dummies(d[["Education", "EmploymentType", "MaritalStatus",
                                        "LoanPurpose"]], drop_first=True).astype(float)], axis=1)
    X = sm.add_constant(X)
    m = sm.Logit(d.Default, X).fit(disp=0)
    ci = m.conf_int()
    out = pd.DataFrame({"odds_ratio": np.exp(m.params), "ci_low": np.exp(ci[0]),
                        "ci_high": np.exp(ci[1]), "p": m.pvalues}).drop("const")
    score = m.predict(X)
    auc = stats.mannwhitneyu(score[d.Default == 1], score[d.Default == 0]).statistic / (
        (d.Default == 1).sum() * (d.Default == 0).sum())
    return out, dict(pseudo_r2=m.prsquared, auc=auc, n=int(m.nobs))


def auc(score, y):
    """Area under the ROC curve via the Mann-Whitney U statistic."""
    s1, s0 = score[y == 1], score[y == 0]
    return stats.mannwhitneyu(s1, s0).statistic / (len(s1) * len(s0))


def tests_table(d):
    """The guide's 11 hypothesis tests, recomputed. alpha = 0.05."""
    D, N = d[d.Default == 1], d[d.Default == 0]
    rows = []

    def add(i, hyp, test, va, vb, p, ename, eff, eff2=np.nan):
        rows.append(dict(id=i, hypothesis=hyp, test=test, value_a=va, value_b=vb, p=p,
                         effect_name=ename, effect=eff, effect_overall_sd=eff2,
                         decision="reject H0" if p < 0.05 else "fail to reject H0"))

    for i, col, label in [("1", "Age", "Age"), ("2", "InterestRate", "Interest rate"),
                          ("3", "Income", "Income"), ("4", "MonthsEmployed", "Months employed"),
                          ("5", "LoanAmount", "Loan amount"), ("6", "CreditScore", "Credit score"),
                          ("7", "LoanTerm", "Loan term")]:
        a, b = D[col], N[col]
        add(i, label + " is the same for defaulters and non-defaulters", "Mann-Whitney U",
            a.mean(), b.mean(), stats.mannwhitneyu(a, b).pvalue, "Cohen d (pooled SD)",
            cohens_d(a, b), (a.mean() - b.mean()) / d[col].std(ddof=1))
    for i, col, label in [("8", "EmploymentType", "employment type"),
                          ("10a", "Education", "education"),
                          ("10b", "MaritalStatus", "marital status"),
                          ("10c", "LoanPurpose", "loan purpose")]:
        ct = pd.crosstab(d[col], d.Default)
        add(i, "Default is independent of " + label, "Chi-square", np.nan, np.nan,
            stats.chi2_contingency(ct, correction=False)[1], "Cramer V", cramers_v(ct))
    ct = pd.crosstab(d.HasCoSigner, d.Default)
    z, pz = proportions_ztest(ct[1].values, ct.sum(axis=1).values)
    add("9", "Default is independent of co-signer", "Chi-square (two-proportion z p="
        + format(pz, ".3g") + ")", d.loc[d.HasCoSigner == "No", "Default"].mean(),
        d.loc[d.HasCoSigner == "Yes", "Default"].mean(),
        stats.chi2_contingency(ct, correction=False)[1], "Cramer V", cramers_v(ct))
    an = anova_rate_by_purpose(d)
    add("11", "Interest rate is equal across loan purposes", "One-way ANOVA",
        an["min_mean"], an["max_mean"], an["p"], "eta squared", an["eta2"])
    return pd.DataFrame(rows)


def hist_bins(x, col):
    """Histogram bin edges aligned to the data's step; prefers a bin width that divides the range exactly."""
    unit = 0.01 if col in ("DTIRatio", "InterestRate") else 1.0
    units = int(round((x.max() - x.min()) / unit)) + 1
    ks = [k for k in range(1, units + 1) if units % k == 0 and 25 <= units / k <= 60]
    k = min(ks, key=lambda k: abs(units / k - 40)) if ks else int(np.ceil(units / 40.0))
    return x.min() - unit / 2 + unit * k * np.arange(int(np.ceil(units / k)) + 1)
