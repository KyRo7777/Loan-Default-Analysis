"""Step 3 of run_all.sh: draw every picture in images/ from the live data."""
import os
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loan_lib import (ROOT, NUM, CAT, BANDS, load, add_features, rate_table, numeric_tests,
                      categorical_tests, logit_odds_ratios, auc, hist_bins)

IMG = os.path.join(ROOT, "images")
os.makedirs(IMG, exist_ok=True)
BLUE, RED, GREY, DARK, GREEN = "#2E6F9E", "#D1495B", "#9AA5B1", "#1F2933", "#3B8F6B"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(os.path.join(IMG, name), dpi=150, bbox_inches="tight", facecolor="white",
                metadata={"Software": None, "Author": "KyRo7777"})
    plt.close(fig)
    print("saved", name)


def bars(ax, t, base, title, ylim=None):
    v = t.rate.values * 100
    ax.bar(range(len(v)), v, color=[RED if x > base * 100 else BLUE for x in v], width=0.72)
    ax.axhline(base * 100, color=DARK, ls="--", lw=1)
    for i, x in enumerate(v):
        ax.text(i, x + 0.4, "%.1f%%" % x, ha="center", va="bottom", fontsize=8, color=DARK,
                bbox=dict(fc="white", ec="none", pad=0.8), zorder=5)
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels([textwrap.fill(str(i), 11) for i in t.index], fontsize=8)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, ylim or v.max() * 1.18)
    ax.set_ylabel("Default rate, %")


def fig_target(d):
    n1 = int(d.Default.sum())
    n0 = len(d) - n1
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["No default", "Default"], [n0, n1], color=[BLUE, RED], width=0.55)
    for i, (n, lab) in enumerate([(n0, "No default"), (n1, "Default")]):
        ax.text(i, n + 3000, "{:,}\n({:.1f}%)".format(n, 100 * n / len(d)), ha="center", fontsize=10)
    ax.set_ylim(0, n0 * 1.18)
    ax.set_ylabel("Loans")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: "{:,.0f}".format(x)))
    ax.set_title("Target balance: %.1f%% of %s loans default" % (100 * n1 / len(d), format(len(d), ",")), loc="left")
    save(fig, "01_target_balance.png")


def fig_distributions(d):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8))
    for ax, c in zip(axes.ravel(), NUM):
        x = d[c]
        bins = hist_bins(x, c)
        ax.hist(x, bins=bins, color=BLUE, edgecolor="white", linewidth=0.3)
        ax.axvline(x.mean(), color=RED, lw=1.5)
        ax.set_title("%s  (skew %.2f)" % (c, x.skew()), loc="left")
        ax.set_yticks([])
    fig.suptitle("Every numeric column is flat (near-uniform): the data looks synthetic",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.text(0.01, 0.005, "Red line = mean. Skew is close to 0 for every column.", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    save(fig, "02_distributions.png")


def fig_rate_by_group(d):
    base = d.Default.mean()
    panels = [("AgeBand", "Age band"), ("RateBand", "Interest rate band"),
              ("IncomeQuartile", "Income quartile"), ("TenureBand", "Months employed"),
              ("ScoreBand", "Credit score band"), ("EmploymentType", "Employment type"),
              ("Education", "Education"), ("MaritalStatus", "Marital status"),
              ("LoanPurpose", "Loan purpose"), ("HasCoSigner", "Has co-signer"),
              ("HasDependents", "Has dependents"), ("HasMortgage", "Has mortgage")]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5))
    for ax, (c, t) in zip(axes.ravel(), panels):
        bars(ax, rate_table(d, c), base, t, ylim=24)
    fig.suptitle("Default rate by borrower and loan characteristics", x=0.01, ha="left",
                 fontweight="bold", fontsize=14)
    fig.text(0.01, 0.005, "Dashed line = portfolio average (%.1f%%). Red bars are above it, blue bars below. "
             "Same y-axis in every panel, so bar heights are comparable." % (100 * base), fontsize=10)
    fig.tight_layout(rect=(0, 0.025, 1, 0.965))
    save(fig, "03_default_rate_by_group.png")


def fig_numeric_split(d):
    cols = ["Age", "Income", "InterestRate", "MonthsEmployed", "LoanAmount"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.6))
    for ax, c in zip(axes, cols):
        sns.boxplot(data=d, x="Default", y=c, hue="Default", palette={0: BLUE, 1: RED}, ax=ax,
                    showfliers=False, showmeans=True, legend=False, width=0.55,
                    meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=DARK, markersize=6))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No default", "Default"])
        ax.set_xlabel("")
        m0, m1 = d.loc[d.Default == 0, c].mean(), d.loc[d.Default == 1, c].mean()
        ax.set_title("%s\nmean %s vs %s" % (c, format(m0, ",.1f"), format(m1, ",.1f")), loc="left", fontsize=10)
    fig.suptitle("Defaulters are younger, earn less, pay higher rates, have shorter jobs and borrow more",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.text(0.01, -0.02, "Box = quartiles, line = median, diamond = mean. Panel titles give the mean for no default vs default.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "04_numeric_split_by_default.png")


def fig_corr(d):
    cols = NUM + ["HasMortgage_n", "HasDependents_n", "HasCoSigner_n", "Default"]
    c = d[cols].corr()
    c.index = c.columns = [x.replace("_n", "") for x in cols]
    c = c.iloc[1:, :-1]
    mask = np.triu(np.ones_like(c, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(c, mask=mask, cmap="RdBu_r", center=0, vmin=-0.2, vmax=0.2, annot=True, fmt=".2f",
                annot_kws={"size": 8}, linewidths=0.5, linecolor="white", ax=ax,
                cbar_kws={"label": "Pearson r (colour scale capped at +/-0.2)", "shrink": 0.7})
    ax.set_title("Features are uncorrelated with each other; only the Default row has signal", loc="left")
    save(fig, "05_correlation_heatmap.png")


def fig_heatmaps(d):
    h1 = d.pivot_table(index="AgeBand", columns="RateBand", values="Default", aggfunc="mean", observed=True) * 100
    h2 = d.pivot_table(index="EmploymentType", columns="HasCoSigner", values="Default", aggfunc="mean", observed=True) * 100
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    vmax = max(h1.values.max(), h2.values.max())
    sns.heatmap(h1, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=vmax, ax=axes[0],
                linewidths=1, linecolor="white", cbar=False, annot_kws={"size": 11})
    axes[0].set_title("Age band x interest rate band (default rate, %)", loc="left")
    axes[0].set_xlabel("Interest rate band")
    axes[0].set_ylabel("Age band")
    sns.heatmap(h2, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=vmax, ax=axes[1],
                linewidths=1, linecolor="white", cbar_kws={"label": "Default rate, %"}, annot_kws={"size": 11})
    axes[1].set_title("Employment x co-signer (default rate, %)", loc="left")
    axes[1].set_xlabel("Has co-signer")
    axes[1].set_ylabel("")
    fig.tight_layout()
    save(fig, "06_default_rate_heatmaps.png")


def pretty(t):
    names = {"HasMortgage": "Has mortgage", "HasDependents": "Has dependents", "HasCoSigner": "Has co-signer"}
    if "_" in t:
        a, b = t.split("_", 1)
        return {"EmploymentType": "Employment: ", "Education": "Education: ",
                "MaritalStatus": "Marital: ", "LoanPurpose": "Purpose: "}[a] + b
    return names.get(t, t + " (+1 SD)")


def fig_odds(d):
    o, fit = logit_odds_ratios(d)
    o = o.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(9, 8.5))
    for i, (t, r) in enumerate(o.iterrows()):
        col = GREY if r.p >= 0.05 else (RED if r.odds_ratio > 1 else BLUE)
        ax.errorbar(r.odds_ratio, i, xerr=[[r.odds_ratio - r.ci_low], [r.ci_high - r.odds_ratio]],
                    fmt="o", color=col, capsize=3, markersize=6)
    ax.axvline(1, color=DARK, lw=1, ls="--")
    ax.set_yticks(range(len(o)))
    ax.set_yticklabels([pretty(t) for t in o.index])
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 1.8])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Odds ratio for default (log scale), 95% CI")
    ax.set_title("Logistic regression: odds ratios with all features together", loc="left")
    fig.text(0.01, -0.02, "Red = raises default odds, blue = lowers them, grey = not significant at 0.05. "
             "Reference levels: Bachelor's, Full-time, Divorced, Auto.\nIn-sample AUC %.3f, pseudo R2 %.3f."
             % (fit["auc"], fit["pseudo_r2"]), fontsize=9)
    fig.tight_layout()
    save(fig, "07_odds_ratios.png")


def fig_flags(d):
    base = d.Default.mean() * 100
    t = rate_table(d, "Flags")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    v = t.rate.values * 100
    cols = plt.cm.YlOrRd(np.linspace(0.3, 0.95, len(v)))
    ax.bar(range(len(v)), v, color=cols, width=0.7,
           yerr=[v - t.ci_low.values * 100, t.ci_high.values * 100 - v], capsize=4, ecolor=DARK)
    ax.axhline(base, color=DARK, ls="--", lw=1)
    ax.text(-0.4, base + 1.2, "portfolio average %.1f%%" % base, fontsize=8)
    for i, x in enumerate(v):
        ax.text(i, t.ci_high.values[i] * 100 + 1, "%.1f%%" % x, ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels(["%d flags\nn=%s" % (k, format(int(n), ",")) for k, n in zip(t.index, t.n)])
    ax.set_ylabel("Default rate, % (bars: 95% CI)")
    ax.set_ylim(0, 65)
    ax.set_title("Default rate by number of risk flags", loc="left")
    ax = axes[1]
    fc = [c for c in d.columns if c.startswith("Flag_")]
    lab = {"Flag_Age_lt_30": "Age < 30", "Flag_Rate_gt_18": "Rate > 18%", "Flag_Income_lt_50k": "Income < 50k",
           "Flag_Tenure_lt_24m": "Employed < 24 months", "Flag_No_CoSigner": "No co-signer"}
    y = np.arange(len(fc))
    on = [d.loc[d[c] == 1, "Default"].mean() * 100 for c in fc]
    off = [d.loc[d[c] == 0, "Default"].mean() * 100 for c in fc]
    ax.barh(y - 0.19, on, 0.38, color=RED, label="flag raised")
    ax.barh(y + 0.19, off, 0.38, color=BLUE, label="flag not raised")
    for i in range(len(fc)):
        ax.text(on[i] + 0.3, i - 0.19, "%.1f%%" % on[i], va="center", fontsize=8)
        ax.text(off[i] + 0.3, i + 0.19, "%.1f%%" % off[i], va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([lab[c] for c in fc])
    ax.invert_yaxis()
    ax.set_xlim(0, 24)
    ax.set_xlabel("Default rate, %")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Each flag on its own", loc="left")
    fig.suptitle("Risk flags stack up: from %.1f%% with no flags to %.1f%% with all five"
                 % (v[0], v[-1]), x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "08_risk_flags.png")


def fig_effects(d):
    nt = numeric_tests(d).set_index("variable").cohens_d.abs().sort_values()
    ct = categorical_tests(d).set_index("variable").cramers_v.sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].barh(nt.index, nt.values, color=BLUE)
    for x, ls in [(0.2, "small 0.2"), (0.5, "medium 0.5")]:
        axes[0].axvline(x, color=DARK, ls="--", lw=1)
        axes[0].text(x + 0.01, -0.9, ls, fontsize=8, va="bottom")
    for i, x in enumerate(nt.values):
        axes[0].text(x + 0.01, i, "%.2f" % x, va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.5))
    axes[0].set_xlim(0, 0.7)
    axes[0].set_title("Numeric features: |Cohen d|, defaulters vs not", loc="left")
    axes[1].barh(ct.index, ct.values, color=[RED if v >= 0.1 else BLUE for v in ct.values])
    axes[1].axvline(0.1, color=DARK, ls="--", lw=1)
    axes[1].text(0.105, -0.9, "small 0.1", fontsize=8, va="bottom")
    for i, x in enumerate(ct.values):
        axes[1].text(x + 0.002, i, "%.3f" % x, va="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.5))
    axes[1].set_xlim(0, 0.2)
    axes[1].set_title("Categorical features and bands: Cramer V with Default", loc="left")
    fig.suptitle("Effect sizes: all tests are significant at n = 255k, so size is what matters",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "09_effect_sizes.png")


def fig_pair(d):
    s = d.sample(5000, random_state=42).copy()
    s["Income (k)"] = s.Income / 1000
    s["LoanAmount (k)"] = s.LoanAmount / 1000
    s["Outcome"] = s.Default.map({0: "No default", 1: "Default"})
    g = sns.pairplot(s, vars=["Age", "Income (k)", "InterestRate", "MonthsEmployed", "LoanAmount (k)"],
                     hue="Outcome", hue_order=["No default", "Default"],
                     palette={"No default": BLUE, "Default": RED}, diag_kind="kde", height=2.1,
                     plot_kws=dict(s=9, alpha=0.4, linewidth=0), diag_kws=dict(common_norm=False))
    g.figure.suptitle("Pair plot, random sample of 5,000 loans", x=0.01, y=1.02,
                      ha="left", fontweight="bold", fontsize=13)
    g._legend.remove()
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", color=c, ls="", markersize=9, label=l) for c, l in [(BLUE, "No default"), (RED, "Default")]]
    g.figure.legend(handles=hs, loc="upper right", bbox_to_anchor=(0.97, 0.98), frameon=False, fontsize=11)
    save(g.figure, "10_pairplot.png")


def fig_checks():
    from guide_checks import all_checks
    df = all_checks()
    gm = {"1/6": "6 Observations", "6": "6 Observations", "6 Obs": "6 Observations", "5 Tests": "5 Hypothesis tests",
          "7 Rec": "7 Recommendations", "DATA_PROFILE": "DATA_PROFILE.md"}
    df["grp"] = df.section.str.split(" #").str[0].map(lambda z: gm.get(z, z))
    order = ["DATA_PROFILE.md", "2 Dataset", "3 Cleaning", "5 Hypothesis tests", "6 Observations", "7 Recommendations"]
    t = df.groupby(["grp", "status"]).size().unstack(fill_value=0).reindex(columns=["MATCH", "DIFFERS"], fill_value=0).reindex(order)
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh(t.index, t.MATCH, color=GREEN, label="match")
    ax.barh(t.index, t.DIFFERS, left=t.MATCH, color=RED, label="differs (explained in the CSV)")
    for i, (m, x) in enumerate(zip(t.MATCH, t.DIFFERS)):
        ax.text(m + x + 1, i, "%d of %d match" % (m, m + x), va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, t.sum(axis=1).max() * 1.3)
    ax.set_xlabel("Number of checks")
    ax.legend(frameon=False, loc="lower right")
    n = len(df)
    ax.set_title("Guide values vs live results: %d of %d match, %d differ"
                 % ((df.status == "MATCH").sum(), n, (df.status == "DIFFERS").sum()), loc="left")
    save(fig, "11_guide_checks.png")


def fig_hero(d):
    base = d.Default.mean() * 100
    o, fit = logit_odds_ratios(d)
    ag = rate_table(d, "AgeBand").rate * 100
    ft = rate_table(d, "Flags")
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.6, 2, 2], hspace=0.6, wspace=0.62,
                          top=0.84, bottom=0.08, left=0.05, right=0.98)
    kp = [(format(len(d), ","), "loans analysed"), ("%.1f%%" % base, "overall default rate"),
          ("%.1f%% to %.1f%%" % (ag.iloc[3], ag.iloc[0]), "default rate, age 51+ vs 18-25"),
          ("%.1f%% to %.1f%%" % (ft.rate.iloc[0] * 100, ft.rate.iloc[-1] * 100), "0 risk flags vs all 5 flags")]
    for i, (big, small) in enumerate(kp):
        ax = fig.add_subplot(gs[0, i])
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, color="#EEF2F6", zorder=0))
        ax.text(0.5, 0.60, big, ha="center", va="center", fontsize=22, fontweight="bold", color=DARK)
        ax.text(0.5, 0.17, small, ha="center", va="center", fontsize=10, color="#52606D")
    bars(fig.add_subplot(gs[1, 0:2]), rate_table(d, "AgeBand"), d.Default.mean(), "Default rate by age band", ylim=26)
    bars(fig.add_subplot(gs[1, 2:4]), rate_table(d, "RateBand"), d.Default.mean(), "Default rate by interest rate band", ylim=26)
    ax = fig.add_subplot(gs[2, 0:2])
    v = ft.rate.values * 100
    ax.bar(range(len(v)), v, color=plt.cm.YlOrRd(np.linspace(0.3, 0.95, len(v))), width=0.7,
           yerr=[v - ft.ci_low.values * 100, ft.ci_high.values * 100 - v], capsize=4, ecolor=DARK)
    ax.axhline(base, color=DARK, ls="--", lw=1)
    for i, x in enumerate(v):
        ax.text(i, ft.ci_high.values[i] * 100 + 1, "%.1f%%" % x, ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels(["%d flags" % k for k in ft.index])
    ax.set_ylim(0, 65)
    ax.set_ylabel("Default rate, %")
    ax.set_title("Default rate by number of risk flags (95% CI)", loc="left")
    ax = fig.add_subplot(gs[2, 2:4])
    o = o.loc[NUM + ["HasMortgage", "HasDependents", "HasCoSigner"]].sort_values("odds_ratio")
    for i, (t, r) in enumerate(o.iterrows()):
        col = GREY if r.p >= 0.05 else (RED if r.odds_ratio > 1 else BLUE)
        ax.errorbar(r.odds_ratio, i, xerr=[[r.odds_ratio - r.ci_low], [r.ci_high - r.odds_ratio]],
                    fmt="o", color=col, capsize=3, markersize=5)
    ax.axvline(1, color=DARK, ls="--", lw=1)
    ax.set_yticks(range(len(o)))
    ax.set_yticklabels([pretty(t).replace(" (+1 SD)", "") for t in o.index], fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 1.8])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Odds ratio (numeric columns per +1 SD; log scale), 95% CI")
    ax.set_title("Logistic regression odds ratios (AUC %.2f)" % fit["auc"], loc="left")
    fig.text(0.05, 0.945, "Loan Default Analysis: what drives default across 255k loans",
             fontsize=20, fontweight="bold", color=DARK)
    fig.text(0.05, 0.905, "Age, interest rate, income, job tenure and loan size matter most; loan term does not. "
             "Dashed line = portfolio average. Red bars are above it, blue below.", fontsize=11, color="#52606D")
    fig.text(0.05, 0.02, "Data: Loan Default Prediction dataset (Kaggle, nikhil1e9); near-uniform columns suggest it is synthetic. "
             "All numbers computed live with pandas, scipy and statsmodels.", fontsize=9, color="#52606D")
    save(fig, "hero_dashboard.png")


def main():
    d = add_features(load())
    fig_target(d)
    fig_distributions(d)
    fig_rate_by_group(d)
    fig_numeric_split(d)
    fig_corr(d)
    fig_heatmaps(d)
    fig_odds(d)
    fig_flags(d)
    fig_effects(d)
    fig_pair(d)
    fig_checks()
    fig_hero(d)


if __name__ == "__main__":
    main()
