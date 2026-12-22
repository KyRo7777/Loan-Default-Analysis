"""Step 1 of run_all.sh: compute every table the project reports and save to outputs/."""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loan_lib import (ROOT, NUM, CAT, BANDS, load, add_features, rate_table, summary_table,
                      numeric_tests, categorical_tests, anova_rate_by_purpose,
                      logit_odds_ratios, tests_table, auc)

OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)


def long_rates(d):
    parts = []
    for c in CAT + BANDS:
        t = rate_table(d, c).reset_index().rename(columns={c: "level"})
        t.insert(0, "variable", c)
        t["level"] = t["level"].astype(str)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def main():
    raw = load()
    d = add_features(raw)
    tabs = {}
    tabs["summary_statistics"] = summary_table(d)
    tabs["numeric_tests"] = numeric_tests(d)
    tabs["categorical_tests"] = categorical_tests(d)
    tabs["default_rate_by_group"] = long_rates(d)
    tabs["risk_flags"] = rate_table(d, "Flags").reset_index()
    tabs["risk_tiers"] = rate_table(d, "Tier").reset_index()
    flag_cols = [c for c in d.columns if c.startswith("Flag_")]
    tabs["single_flag_rates"] = pd.DataFrame(
        [dict(flag=c, n_flagged=int(d[c].sum()),
              rate_flagged=d.loc[d[c] == 1, "Default"].mean(),
              rate_not_flagged=d.loc[d[c] == 0, "Default"].mean()) for c in flag_cols])
    heat1 = d.pivot_table(index="AgeBand", columns="RateBand", values="Default",
                          aggfunc="mean", observed=True)
    heat2 = d.pivot_table(index="EmploymentType", columns="HasCoSigner",
                          values="Default", aggfunc="mean", observed=True)
    tabs["heatmap_age_by_rate"] = heat1.reset_index()
    tabs["heatmap_employment_by_cosigner"] = heat2.reset_index()
    tabs["hypothesis_tests"] = tests_table(d)
    orr, fit = logit_odds_ratios(d)
    fit["auc_flags_only"] = auc(d.Flags, d.Default)
    tabs["logit_odds_ratios"] = orr.reset_index().rename(columns={"index": "term"})
    tabs["logit_fit"] = pd.DataFrame([fit])
    tabs["anova_rate_by_purpose"] = pd.DataFrame([anova_rate_by_purpose(d)])
    cols = NUM + ["HasMortgage_n", "HasDependents_n", "HasCoSigner_n", "Default"]
    tabs["correlation_matrix"] = d[cols].corr().reset_index().rename(columns={"index": "variable"})
    for name, t in tabs.items():
        t.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    if "--dump" in sys.argv:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        pd.set_option("display.max_rows", 500)
        with open(os.path.join(OUT, "_dump.txt"), "w") as f:
            for name, t in tabs.items():
                f.write("\n### " + name + "\n" + t.round(5).to_string(index=False) + "\n")
            y = d[(d.Age < 30) & (d.EmploymentType == "Unemployed") & (d.InterestRate > 18)]
            f.write("\n### combo young+unemployed+rate>18: n=%d rate=%.4f\n" % (len(y), y.Default.mean()))
            f.write("rows %d default %d rate %.5f\n" % (len(d), d.Default.sum(), d.Default.mean()))
    print("wrote", len(tabs), "tables to outputs/")


if __name__ == "__main__":
    main()
