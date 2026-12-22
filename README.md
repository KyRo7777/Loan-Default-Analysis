# Loan Default Analysis

![Loan default dashboard](images/hero_dashboard.png)

**A statistical EDA of 255,347 loans: which borrower and loan traits go with default, how strong each effect is, and a simple risk-flag rule a credit-policy team can use.** Python (pandas, scipy, statsmodels, seaborn), an executed notebook and a one-page policy recommendation. The data is a public Kaggle file that looks synthetic, and the write-up says so.

## Key findings

1. **Default rate 11.6%** (29,653 of 255,347 loans).
2. **Age is the strongest driver:** 20.8% default at 18-25, 16.1% at 26-35, 10.8% at 36-50 and 6.1% at 51+ (Cohen d -0.53, a medium effect).
3. **Interest rate:** 6.6% default at 8% or less, rising to 17.0% above 18%.
4. **Income and tenure:** the lowest income quartile defaults at 17.4% against 9.0%-10.5% for the rest; under 12 months employed 17.0%, 6+ years 8.5%.
5. **Categorical features are weak** (Cramer V at most 0.046): unemployed 13.6% vs full-time 9.5%; no co-signer 12.9% vs 10.4%.
6. **Loan term has no effect** (p = 0.78). Credit score (d = 0.11) and DTI ratio (d = 0.06) are statistically real but tiny.
7. **Risk flags stack up** (age under 30, rate above 18%, income under 50k, employed under 24 months, no co-signer): 4.5% with no flags, then 7.7%, 13.2%, 22.9%, 34.5%, and **52.9%** with all five. As tiers: 0-1 flags 6.8% (53.2% of loans), 2 flags 13.2%, 3+ flags 25.1% (15.3% of loans). Flag count alone ranks borrowers with AUC 0.67; the full logistic regression reaches 0.75.
8. **Young, unemployed and priced above 18%:** 4,391 loans with 33.0% default.
9. **The data looks synthetic.** Every numeric column is flat and no two features correlate by more than 0.005. Interest rate is therefore not priced for risk here, so the "high rate causes default" reading in the brief cannot be concluded from this file.

## Gallery

<table>
<tr>
<td width="50%" valign="top"><a href="images/03_default_rate_by_group.png"><img src="images/03_default_rate_by_group.png" alt="Default rate by every feature"></a><br><sub><b>Default rate by every feature.</b> Twelve panels on one y-axis; red bars sit above the portfolio average.</sub></td>
<td width="50%" valign="top"><a href="images/08_risk_flags.png"><img src="images/08_risk_flags.png" alt="Risk flags and tiers"></a><br><sub><b>Risk flags and tiers.</b> Default rate climbs with the number of flags; error bars are 95% intervals.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="images/06_default_rate_heatmaps.png"><img src="images/06_default_rate_heatmaps.png" alt="Two-way heat maps"></a><br><sub><b>Two-way heat maps.</b> Age x interest rate and employment x co-signer.</sub></td>
<td width="50%" valign="top"><a href="images/07_odds_ratios.png"><img src="images/07_odds_ratios.png" alt="Odds ratios"></a><br><sub><b>Odds ratios.</b> Logistic regression with all features together.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="images/09_effect_sizes.png"><img src="images/09_effect_sizes.png" alt="Effect sizes"></a><br><sub><b>Effect sizes.</b> Cohen d and Cramer V put every test on one scale.</sub></td>
<td width="50%" valign="top"><a href="images/04_numeric_split_by_default.png"><img src="images/04_numeric_split_by_default.png" alt="Defaulters vs the rest"></a><br><sub><b>Defaulters vs the rest.</b> Box plots of the five strongest numeric features.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="images/02_distributions.png"><img src="images/02_distributions.png" alt="Distributions"></a><br><sub><b>Distributions.</b> Flat histograms are the sign of synthetic data.</sub></td>
<td width="50%" valign="top"><a href="images/05_correlation_heatmap.png"><img src="images/05_correlation_heatmap.png" alt="Correlations"></a><br><sub><b>Correlations.</b> Features are independent of each other.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="images/10_pairplot.png"><img src="images/10_pairplot.png" alt="Pair plot"></a><br><sub><b>Pair plot.</b> 5,000-loan sample, coloured by outcome.</sub></td>
<td width="50%" valign="top"><a href="images/01_target_balance.png"><img src="images/01_target_balance.png" alt="Target balance"></a><br><sub><b>Target balance.</b> Class balance of the Default flag.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="images/credit_policy_page.png"><img src="images/credit_policy_page.png" alt="Credit-policy page"></a><br><sub><b>Credit-policy page.</b> Page 1 of credit_policy_recommendation.pdf, rendered.</sub></td>
</tr>
</table>

## What is in the repo

| Deliverable | File | Notes |
|---|---|---|
| Notebook (cleaning, EDA, tests, segmentation) | [loan_default_eda.ipynb](loan_default_eda.ipynb) | Executed, 30 cells; every number printed by the cell that computes it |
| One-page credit-policy recommendation | [credit_policy_recommendation.pdf](credit_policy_recommendation.pdf) | Numbers computed by [src/make_policy_pdf.py](src/make_policy_pdf.py) |
| Original project brief | [PROJECT_GUIDE.md](PROJECT_GUIDE.md) | Unchanged, SHA-256 verified |
| Column profile | [DATA_PROFILE.md](DATA_PROFILE.md) | Unchanged, SHA-256 verified |
| Data | [data/Loan_default.csv](data/Loan_default.csv) | 255,347 rows x 18 columns |
| Result tables (15 CSVs) | [outputs/](outputs) | Summary stats, tests, rates by group, odds ratios, flags |
| Guide check results | [outputs/guide_checks.csv](outputs/guide_checks.csv) | 134 checks with guide value, live value, status, explanation |
| Shared analysis code | [src/loan_lib.py](src/loan_lib.py) | Features, tests, effect sizes, Wilson intervals, logistic regression |
| Independent check | [src/independent_check.py](src/independent_check.py) | csv + numpy only |
| Tests | [tests/test_loan_default.py](tests/test_loan_default.py) | 14 pytest tests |
| Run everything | [run_all.sh](run_all.sh) | Data to tables, pictures, notebook, PDF, README, checks |
| Pictures | [images/](images) | 13 PNGs, most shown above |
| Notebook run on Kaggle (executed) | [kaggle/loan_default_analysis_kaggle.ipynb](kaggle/loan_default_analysis_kaggle.ipynb) | Same code, run on Kaggle; screenshots of its outputs are in [images/](images) |

## Pipeline

```mermaid
flowchart LR
  A["Loan_default.csv<br/>255,347 loans"] --> B["loan_lib.py<br/>clean + features + stats"]
  B --> C["run_analysis.py<br/>15 tables in outputs/"]
  B --> D["guide_checks.py<br/>134 guide checks"]
  B --> E["make_figures.py<br/>13 images"]
  B --> F["build_notebook.py<br/>executed notebook"]
  B --> G["make_policy_pdf.py<br/>one-page PDF"]
  C --> H["independent_check.py<br/>csv + numpy only"]
  C --> I["pytest<br/>14 tests"]
  D --> I
  E --> I
  F --> I
  G --> I
  H --> I
```

## Run on Kaggle

The code was also run on Kaggle, in the notebook [kaggle/loan_default_analysis_kaggle.ipynb](kaggle/loan_default_analysis_kaggle.ipynb) (built by [kaggle/build_kaggle_notebook.py](kaggle/build_kaggle_notebook.py) from the same source files). Results printed by that run: input file equals the guide's file: **True**; **134 guide checks run, 130 match, 4 differ** (every check is listed, and the differing ones show the guide's number next to the real one); independent check **171 of 171**; **14 tests passed**.

<a href="images/kaggle_1_dataset_hash_equals_guide.jpg"><img src="images/kaggle_1_dataset_hash_equals_guide.jpg" width="49%" alt="kaggle_1_dataset_hash_equals_guide"></a>
<a href="images/kaggle_2_134_checks_130_match.jpg"><img src="images/kaggle_2_134_checks_130_match.jpg" width="49%" alt="kaggle_2_134_checks_130_match"></a>
<a href="images/kaggle_3_four_differences_a.jpg"><img src="images/kaggle_3_four_differences_a.jpg" width="49%" alt="kaggle_3_four_differences_a"></a>
<a href="images/kaggle_4_four_differences_b.jpg"><img src="images/kaggle_4_four_differences_b.jpg" width="49%" alt="kaggle_4_four_differences_b"></a>
<a href="images/kaggle_5_independent_check_171_of_171.jpg"><img src="images/kaggle_5_independent_check_171_of_171.jpg" width="49%" alt="kaggle_5_independent_check_171_of_171"></a>
<a href="images/kaggle_6_pytest_14_passed.jpg"><img src="images/kaggle_6_pytest_14_passed.jpg" width="49%" alt="kaggle_6_pytest_14_passed"></a>
<a href="images/kaggle_7_pictures_built_on_kaggle.jpg"><img src="images/kaggle_7_pictures_built_on_kaggle.jpg" width="49%" alt="kaggle_7_pictures_built_on_kaggle"></a>

## Checks

**Guide values vs live results: 130 of 134 match.** The guide (PROJECT_GUIDE.md) states numbers in its observations, tests table, cleaning table and recommendations; each one is recomputed from the data and compared within the guide's own rounding. The 4 that differ are explained here and in the CSV:

| Claim | Guide | Live | Why |
|---|---|---|---|
| largest category share overall, % ('each level ~20-33%') | 33 | 50.0268 | the three Yes/No columns split 50/50, so 'each level 20-33%' is true only for the four columns with 3-5 levels |
| Cohen d with the textbook pooled SD | -0.52 | -0.531231 | the guide divides by the overall SD (gives -0.524); the pooled-SD formula gives -0.531, which rounds to -0.53. Same 'medium' effect, different convention |
| credit score effect called 'small' (0.2 <= \|d\| < 0.5) | 1 | 0 | \|d\| = 0.11 is below Cohen's 'small' threshold of 0.2, so it is negligible, not small |
| default rate, under 12 months employed, % | 16.9 | 16.9679 | live value is 16.97%, which rounds to 17.0; the guide truncated instead of rounding |

![Guide checks](images/11_guide_checks.png)

Other places where the guide is loose, none of which changes a conclusion:

- "Dependents, mortgage, education and purpose shift default by only 1-2 points": the gaps run from about 1.5 to 2.3 points, so "1-2" is a mild understatement.
- "DTI ratio has no effect": with 255k rows it is statistically significant, just tiny (d = 0.06).
- "The high rate may itself cause defaults": the file cannot show that; see finding 9.
- Hypothesis 9 and 10 effect sizes (Cramer V) and every mean in the tests table match as printed.

**Independent check:** [src/independent_check.py](src/independent_check.py) recomputes 171 numbers (group counts, Wilson intervals, Cohen d, a chi-square with its exact p-value, correlations, ANOVA eta squared and all 23 logistic-regression odds ratios by Newton-Raphson) using only the csv module and numpy. **171 of 171 agree** with the pandas/scipy/statsmodels pipeline.

**Tests:** `python -m pytest` runs 14 tests: data hash equals the guide's file, data is clean, flags and tiers are consistent, every guide check matches or carries an explanation, the independent check passes, images contain no tool metadata, the PDF is one page, and the notebook ran without errors.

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
