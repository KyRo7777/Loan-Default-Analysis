"""Compare every number the guide (PROJECT_GUIDE.md, DATA_PROFILE.md) states with a live recomputation.

Each check has the guide's value, the live value, a tolerance equal to the guide's own
rounding, a status (MATCH / DIFFERS) and, for DIFFERS, the reason.
Run:  python src/guide_checks.py   ->  outputs/guide_checks.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loan_lib import (ROOT, NUM, CAT, BANDS, load, add_features, rate_table, summary_table,
                      categorical_tests, tests_table)

GUIDE_DATA_SHA256 = "1d7556a9071e7f9e872dc05a0cad174229fb1164b1cf3470ad35eed195c24278"


def fmt(x):
    if isinstance(x, (tuple, str)):
        return str(x)
    return format(float(x), ".6g")


def run_checks():
    raw = load()
    d = add_features(raw)
    rows = []

    def chk(sec, claim, guide, live, tol=0.0, why="", kind="eq"):
        if kind == "eq":
            ok = abs(float(guide) - float(live)) <= tol + 1e-12
        elif kind == "lt":
            ok = float(live) < float(guide)
        elif kind == "range":
            ok = guide[0] <= float(live) <= guide[1]
        else:
            ok = guide == live
        rows.append(dict(section=sec, claim=claim, guide=fmt(guide), live=fmt(live),
                         tolerance=tol if kind == "eq" else kind,
                         status="MATCH" if ok else "DIFFERS", explanation="" if ok else why))

    rt = lambda col: rate_table(d, col).rate * 100
    chk("2 Dataset", "rows", 255347, len(raw))
    chk("2 Dataset", "columns", 18, raw.shape[1])
    chk("1/6", "default rate, %", 11.6, 100 * d.Default.mean(), 0.05)
    chk("6", "defaults, thousand", 29.7, d.Default.sum() / 1000, 0.05)
    chk("3 Cleaning", "missing values", 0, int(raw.isna().sum().sum()))
    chk("3 Cleaning", "duplicate rows", 0, int(raw.duplicated().sum()))
    chk("3 Cleaning", "LoanID unique (1 = yes)", 1, int(raw.LoanID.is_unique))
    rng = dict(Age=(18, 69), Income=(15000, 149999), LoanAmount=(5000, 249999),
               CreditScore=(300, 849), MonthsEmployed=(0, 119), NumCreditLines=(1, 4),
               InterestRate=(2, 25), LoanTerm=(12, 60), DTIRatio=(0.1, 0.9))
    for c, (lo, hi) in rng.items():
        chk("2 Dataset", c + " minimum", lo, raw[c].min())
        chk("2 Dataset", c + " maximum", hi, raw[c].max())
    uniq = dict(Age=52, Income=114620, LoanAmount=158729, CreditScore=550, MonthsEmployed=120,
                NumCreditLines=4, InterestRate=2301, LoanTerm=5, DTIRatio=81)
    for c, u in uniq.items():
        chk("DATA_PROFILE", c + " unique values", u, raw[c].nunique())
    tops = dict(Education=("Bachelor's", 64366), EmploymentType=("Part-time", 64161),
                MaritalStatus=("Married", 85302), HasMortgage=("Yes", 127677),
                HasDependents=("Yes", 127742), LoanPurpose=("Business", 51298),
                HasCoSigner=("Yes", 127701))
    for c, (name, cnt) in tops.items():
        vc = raw[c].value_counts()
        chk("DATA_PROFILE", c + " most frequent value", name, vc.index[0], kind="text")
        chk("DATA_PROFILE", c + " its count", cnt, vc.iloc[0])
    st = summary_table(d)
    chk("3 Cleaning", "IQR outliers in all numeric columns", 0, int(st.iqr_outliers.sum()))
    chk("3 Cleaning", "largest absolute skew ('skew = 0')", 0, st["skew"].abs().max(), 0.01)
    sh = {c: raw[c].value_counts(normalize=True) * 100 for c in CAT}
    allsh = pd.concat(sh.values())
    multi = pd.concat([v for c, v in sh.items() if len(v) > 2])
    chk("3 Cleaning", "smallest category share, % ('~20%')", 20, allsh.min(), 1.0)
    chk("3 Cleaning", "largest share among multi-level columns, % ('~33%')", 33, multi.max(), 1.0)
    chk("3 Cleaning", "largest category share overall, % ('each level ~20-33%')", 33,
        allsh.max(), 1.0, "the three Yes/No columns split 50/50, so 'each level 20-33%' is true "
        "only for the four columns with 3-5 levels")
    T = tests_table(d).set_index("id")
    gm = {"1": (36.6, 44.4, 1, 0.05), "2": (15.9, 13.2, 1, 0.05), "3": (71.8, 83.9, 1e3, 0.05),
          "4": (50, 61, 1, 0.5), "5": (144.5, 125.4, 1e3, 0.05), "6": (559, 576, 1, 0.5)}
    names = {"1": "age, years", "2": "interest rate, %", "3": "income, thousand",
             "4": "months employed", "5": "loan amount, thousand", "6": "credit score"}
    gd = {"1": -0.52, "2": 0.41, "3": -0.31, "4": -0.30, "5": 0.27, "6": -0.11}
    for i, (ga, gb, sc, tol) in gm.items():
        chk("5 Tests #" + i, names[i] + ": defaulters", ga, T.loc[i, "value_a"] / sc, tol)
        chk("5 Tests #" + i, names[i] + ": non-defaulters", gb, T.loc[i, "value_b"] / sc, tol)
        chk("5 Tests #" + i, "Cohen d, difference / overall SD", gd[i],
            T.loc[i, "effect_overall_sd"], 0.005)
        chk("5 Tests #" + i, "p < 0.05 (1 = significant)", 1, int(T.loc[i, "p"] < 0.05))
    chk("5 Tests #1", "Cohen d with the textbook pooled SD", -0.52, T.loc["1", "effect"], 0.005,
        "the guide divides by the overall SD (gives -0.524); the pooled-SD formula gives -0.531, "
        "which rounds to -0.53. Same 'medium' effect, different convention")
    chk("5 Tests #1", "age effect called 'medium' (|d| >= 0.5)", 1, int(abs(T.loc["1", "effect"]) >= 0.5))
    chk("5 Tests #6", "credit score effect called 'small' (0.2 <= |d| < 0.5)", 1,
        int(0.2 <= abs(T.loc["6", "effect"]) < 0.5), 0,
        "|d| = 0.11 is below Cohen's 'small' threshold of 0.2, so it is negligible, not small")
    chk("5 Tests #7", "loan term mean, defaulters", 36.05, T.loc["7", "value_a"], 0.005)
    chk("5 Tests #7", "loan term mean, non-defaulters", 36.02, T.loc["7", "value_b"], 0.005)
    chk("5 Tests #7", "loan term p-value", 0.78, T.loc["7", "p"], 0.005)
    chk("5 Tests #8", "employment chi-square, log10 p ('p = 1e-114')", -114,
        np.log10(T.loc["8", "p"]), 1.0)
    chk("5 Tests #8", "employment Cramer V", 0.046, T.loc["8", "effect"], 0.0005)
    chk("5 Tests #9", "default rate without co-signer, %", 12.9, T.loc["9", "value_a"] * 100, 0.05)
    chk("5 Tests #9", "default rate with co-signer, %", 10.4, T.loc["9", "value_b"] * 100, 0.05)
    chk("5 Tests #9", "co-signer Cramer V", 0.039, T.loc["9", "effect"], 0.0005)
    for i, c in [("10a", "education"), ("10b", "marital status"), ("10c", "loan purpose")]:
        chk("5 Tests #10", c + " Cramer V in 0.02-0.03", (0.02, 0.03), T.loc[i, "effect"], kind="range")
        chk("5 Tests #10", c + " significant (1 = yes)", 1, int(T.loc[i, "p"] < 0.05))
    chk("5 Tests #11", "interest rate by purpose, lowest mean %", 13.47, T.loc["11", "value_a"], 0.005)
    chk("5 Tests #11", "interest rate by purpose, highest mean %", 13.53, T.loc["11", "value_b"], 0.005)
    chk("5 Tests #11", "ANOVA p-value", 0.55, T.loc["11", "p"], 0.005)
    chk("5 Tests #11", "eta squared ('about 0')", 0, T.loc["11", "effect"], 0.001)
    return d, rows, chk, rt, T


def all_checks():
    d, rows, chk, rt, T = run_checks()
    D, N = d[d.Default == 1], d[d.Default == 0]
    age, rate, inc, ten, emp = (rt(c) for c in ["AgeBand", "RateBand", "IncomeQuartile",
                                                "TenureBand", "EmploymentType"])
    chk("5 Tests #1", "age p-value ('p = 0', < 1e-100)", 1e-100, T.loc["1", "p"], kind="lt")
    for lab, g in zip(["18-25", "26-35", "36-50", "51+"], [20.8, 16.1, 10.8, 6.1]):
        chk("6 Obs #2", "default rate, age " + lab + ", %", g, age[lab], 0.05)
    for lab, g in zip(["<=8%", "8-13%", "13-18%", ">18%"], [6.6, 9.3, 12.3, 17.0]):
        chk("6 Obs #3", "default rate, interest rate " + lab + ", %", g, rate[lab], 0.05)
    chk("6 Obs #4", "lowest income quartile upper bound, thousand ('< 49k')", 49,
        d.Income.quantile(0.25) / 1000, 0.5)
    chk("6 Obs #4", "default rate, lowest income quartile, %", 17.4, inc["Q1 (lowest)"], 0.05)
    chk("6 Obs #4", "other three quartiles, lowest rate % ('about 9')", 9.0,
        inc.iloc[1:].min(), 0.05)
    chk("6 Obs #4", "other three quartiles, highest rate % ('10.5')", 10.5,
        inc.iloc[1:].max(), 0.05)
    chk("6 Obs #5", "default rate, under 12 months employed, %", 16.9, ten["<12m"], 0.05,
        "live value is 16.97%, which rounds to 17.0; the guide truncated instead of rounding")
    chk("6 Obs #5", "default rate, 6-10 years employed (72+ months), %", 8.5, ten["72m+"], 0.05)
    chk("6 Obs #6", "default rate, unemployed, %", 13.6, emp["Unemployed"], 0.05)
    chk("6 Obs #6", "default rate, full-time, %", 9.5, emp["Full-time"], 0.05)
    for c in ["HasDependents", "HasMortgage", "Education", "LoanPurpose"]:
        r = rt(c)
        chk("6 Obs #6", c + ": gap between best and worst level, points (guide: 1-2)",
            (0.5, 2.5), r.max() - r.min(), kind="range")
    ct = categorical_tests(d, CAT)
    chk("6 Obs #6", "largest Cramer V over the 7 categoricals (guide: < 0.05)", 0.05,
        ct.cramers_v.max(), kind="lt")
    chk("6 Obs #7", "DTI ratio effect, d (overall SD)", 0.06,
        (D.DTIRatio.mean() - N.DTIRatio.mean()) / d.DTIRatio.std(), 0.005)
    dd = {c: abs(D[c].mean() - N[c].mean()) / d[c].std() for c in NUM}
    allv = pd.concat([ct.set_index("variable").cramers_v,
                      categorical_tests(d, BANDS).set_index("variable").cramers_v])
    chk("6 Obs #2", "strongest numeric driver by |d|", "Age", max(dd, key=dd.get), kind="text")
    chk("6 Obs #2", "strongest driver by Cramer V (bands and categoricals)", "AgeBand",
        allv.idxmax(), kind="text")
    fr = rate_table(d, "Flags").rate * 100
    for k, g in enumerate([4.5, 7.7, 13.2, 22.9, 34.5, 52.9]):
        chk("6 Obs #8", "default rate with %d risk flags, %%" % k, g, fr[k], 0.05)
    y = d[(d.Age < 30) & (d.EmploymentType == "Unemployed") & (d.InterestRate > 18)]
    chk("6 Obs #9", "young + unemployed + rate > 18%: loans", 4391, len(y))
    chk("6 Obs #9", "same segment, default rate % ('33%')", 33, 100 * y.Default.mean(), 0.5)
    chk("7 Rec #1", "3+ flags, lowest default rate % ('23')", 23, fr[[3, 4, 5]].min(), 0.5)
    chk("7 Rec #1", "3+ flags, highest default rate % ('53')", 53, fr[[3, 4, 5]].max(), 0.5)
    chk("7 Rec #3", "loans priced above 18%: default rate % ('17')", 17, rate[">18%"], 0.5)
    df = pd.DataFrame(rows)
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def main():
    df = all_checks()
    df.to_csv(os.path.join(ROOT, "outputs", "guide_checks.csv"), index=False)
    print(df.status.value_counts().to_string())
    print(df[df.status == "DIFFERS"][["id", "claim", "guide", "live"]].to_string(index=False))


if __name__ == "__main__":
    main()
