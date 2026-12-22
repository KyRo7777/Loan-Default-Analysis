"""Step 5 of run_all.sh: the one-page credit-policy recommendation, every number computed live."""
import os
import sys
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loan_lib import ROOT, NUM, load, add_features, rate_table, tests_table, logit_odds_ratios, auc

d = add_features(load())
T = tests_table(d).set_index("id")
rt = lambda c: rate_table(d, c)
age, rate, inc, ten, emp, co = rt("AgeBand"), rt("RateBand"), rt("IncomeQuartile"), rt("TenureBand"), rt("EmploymentType"), rt("HasCoSigner")
tiers, flags = rt("Tier"), rt("Flags")
orr, fit = logit_odds_ratios(d)
pct = lambda x: "%.1f%%" % (100 * x)
rate_corr = d[NUM + ["HasMortgage_n", "HasDependents_n", "HasCoSigner_n"]].corr()["InterestRate"].drop("InterestRate").abs().max()
fl = {c: (d.loc[d[c] == 1, "Default"].mean(), d.loc[d[c] == 0, "Default"].mean()) for c in d.columns if c.startswith("Flag_")}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=21, leading=25, alignment=0, spaceAfter=2)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=9.8, leading=13, textColor=colors.HexColor("#52606D"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=13.5, leading=17, spaceBefore=13, spaceAfter=4, textColor=colors.HexColor("#1F2933"))
B = ParagraphStyle("B", parent=ss["Normal"], fontSize=10.6, leading=14.6, leftIndent=10, bulletIndent=0)
CELL = ParagraphStyle("CELL", parent=ss["Normal"], fontSize=10, leading=12.6)


def bullets(items):
    return [Paragraph(t, B, bulletText="\u2022") for t in items]


story = [
    Paragraph("Credit-policy recommendation: flag-based risk tiers", H1),
    Paragraph("Based on %s loans (Kaggle Loan Default Prediction dataset). The columns are near-uniform, so the data "
              "looks synthetic: treat every finding as a hypothesis to validate on real loans." % format(len(d), ","), SUB),
    Paragraph("What the data shows", H2),
]
story += bullets([
    "<b>Default rate %s</b> (%s of %s loans)." % (pct(d.Default.mean()), format(int(d.Default.sum()), ","), format(len(d), ",")),
    "<b>Age is the strongest driver:</b> %s default at 18-25, %s at 26-35, %s at 36-50, %s at 51+ (Cohen d %.2f)."
    % (pct(age.rate.iloc[0]), pct(age.rate.iloc[1]), pct(age.rate.iloc[2]), pct(age.rate.iloc[3]), T.loc["1", "effect"]),
    "<b>Interest rate:</b> %s default at 8%% or less, %s at 8-13%%, %s at 13-18%%, %s above 18%%."
    % (pct(rate.rate.iloc[0]), pct(rate.rate.iloc[1]), pct(rate.rate.iloc[2]), pct(rate.rate.iloc[3])),
    "<b>Income and tenure:</b> lowest income quartile %s vs %s-%s for the rest; under 12 months employed %s vs %s at 6+ years."
    % (pct(inc.rate.iloc[0]), pct(inc.rate.iloc[1:].min()), pct(inc.rate.iloc[1:].max()), pct(ten.rate.iloc[0]), pct(ten.rate.iloc[-1])),
    "<b>Weak or no effect:</b> unemployed %s vs full-time %s; no co-signer %s vs %s; loan term p = %.2f; credit score d = %.2f; DTI d = %.2f."
    % (pct(emp.loc["Unemployed", "rate"]), pct(emp.loc["Full-time", "rate"]), pct(co.loc["No", "rate"]), pct(co.loc["Yes", "rate"]),
       T.loc["7", "p"], abs(T.loc["6", "effect"]), (d.loc[d.Default == 1, "DTIRatio"].mean() - d.loc[d.Default == 0, "DTIRatio"].mean()) / d.DTIRatio.std()),
])
story.append(Paragraph("Proposed risk tiers (count the flags: age under 30, rate above 18%, income under 50k, employed under 24 months, no co-signer)", H2))
acts = ["Auto-approve", "Standard review", "Manual underwriting, or require a co-signer"]
rows = [["Tier", "Loans", "Share", "Default rate (95% CI)", "Action"]]
for (name, r), a in zip(tiers.iterrows(), acts):
    rows.append([name, format(int(r.n), ","), pct(r.n / len(d)), "%s (%s to %s)" % (pct(r.rate), pct(r.ci_low), pct(r.ci_high)), Paragraph(a, CELL)])
tb = Table(rows, colWidths=[4.6 * cm, 2 * cm, 1.8 * cm, 4.4 * cm, 4.6 * cm])
tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2933")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD2D9")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
story += [tb, Paragraph("Default rate by flag count: " + ", ".join("%d flags %s" % (k, pct(v)) for k, v in flags.rate.items()) + ".", SUB)]
story.append(Paragraph("Recommendations", H2))
story += bullets([
    "<b>1. Adopt the flag tiers now.</b> %s of loans (0-1 flags) default at %s; the 3+ flag group is %s of loans and defaults at %s."
    % (pct(tiers.n.iloc[0] / len(d)), pct(tiers.rate.iloc[0]), pct(tiers.n.iloc[2] / len(d)), pct(tiers.rate.iloc[2])),
    "<b>2. Young and short-tenure applicants:</b> require a co-signer or a smaller first loan. Under-30s default at %s vs %s; under 24 months employed %s vs %s."
    % (pct(fl["Flag_Age_lt_30"][0]), pct(fl["Flag_Age_lt_30"][1]), pct(fl["Flag_Tenure_lt_24m"][0]), pct(fl["Flag_Tenure_lt_24m"][1])),
    "<b>3. Review pricing above 18%%.</b> Those loans default at %s. Interest rate is uncorrelated with every other borrower feature (largest |r| = %.3f), "
    "so rates are not priced for risk here; pilot lower rates before concluding that rate causes default." % (pct(rate.rate.iloc[3]), rate_corr),
    "<b>4. Cap loan size for the lowest income quartile</b> (default %s; each +1 SD of loan amount raises default odds by a factor of %.2f)."
    % (pct(inc.rate.iloc[0]), orr.loc["LoanAmount", "odds_ratio"]),
    "<b>5. Do not over-weight credit score, loan term or DTI.</b> Their effects are negligible next to age, rate, income and tenure.",
])
story.append(Paragraph("Limits", H2))
story += bullets([
    "Associations in observational, apparently synthetic data; no causal claim. The flag thresholds come from the project brief and were not tuned or validated out of sample.",
    "Flag count alone ranks borrowers with AUC %.3f; the full logistic regression reaches %.3f in sample. Next step: a validated predictive model on real loans." % (auc(d.Flags, d.Default), fit["auc"]),
])


def meta(canv, doc_):
    canv.setAuthor("KyRo7777")
    canv.setTitle("Credit-policy recommendation: loan default risk tiers")
    canv.setCreator("KyRo7777")
    canv._doc.info.producer = "KyRo7777"


out = os.path.join(ROOT, "credit_policy_recommendation.pdf")
doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.4 * cm, bottomMargin=1.2 * cm,
                        author="KyRo7777", title="Credit-policy recommendation: loan default risk tiers", creator="KyRo7777")
doc.build(story, onFirstPage=meta, onLaterPages=meta)
raw_pdf = open(out, "rb").read().replace(b"ReportLab", b"KyRo7777 ").replace(b"reportlab", b"kyro7777 ")
open(out, "wb").write(raw_pdf)
assert doc.page == 1, "policy sheet must stay on one page, got %d" % doc.page
print("wrote", out, "pages:", doc.page)
