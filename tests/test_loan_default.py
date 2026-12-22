"""pytest suite: data integrity, guide check values vs live results, and the deliverables themselves."""
import hashlib
import json
import os
import re
import subprocess
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import loan_lib as L
from guide_checks import all_checks, GUIDE_DATA_SHA256

IMAGES = ["hero_dashboard", "01_target_balance", "02_distributions", "03_default_rate_by_group",
          "04_numeric_split_by_default", "05_correlation_heatmap", "06_default_rate_heatmaps",
          "07_odds_ratios", "08_risk_flags", "09_effect_sizes", "10_pairplot", "11_guide_checks", "credit_policy_page"]
EXPECTED_DIFFERENCES = ["largest category share overall", "Cohen d with the textbook pooled SD",
                        "credit score effect called 'small'", "default rate, under 12 months employed"]


@pytest.fixture(scope="session")
def d():
    return L.add_features(L.load())


@pytest.fixture(scope="session")
def checks():
    return all_checks()


def test_data_file_is_the_guide_file():
    assert hashlib.sha256(open(L.DATA, "rb").read()).hexdigest() == GUIDE_DATA_SHA256


def test_shape_and_default_rate(d):
    assert len(d) == 255347
    assert int(d.Default.sum()) == 29653
    assert round(100 * d.Default.mean(), 1) == 11.6


def test_data_is_clean():
    raw = L.load()
    assert raw.isna().sum().sum() == 0
    assert raw.duplicated().sum() == 0 and raw.LoanID.is_unique


def test_bands_cover_every_row(d):
    for c in L.BANDS + ["Tier"]:
        assert d[c].notna().all(), c


def test_flags_are_the_sum_of_five_flags(d):
    assert (d.Flags == d[L.FLAG_COLS].sum(axis=1)).all()
    assert d.Flags.min() == 0 and d.Flags.max() == 5
    assert L.rate_table(d, "Tier").n.sum() == len(d)


def test_default_rate_rises_with_flags(d):
    r = L.rate_table(d, "Flags")
    assert r.rate.is_monotonic_increasing
    assert ((r.ci_low < r.rate) & (r.rate < r.ci_high)).all()


def test_every_guide_check_matches_or_is_explained(checks):
    bad = checks[(checks.status == "DIFFERS") & (checks.explanation.fillna("").str.len() == 0)]
    assert bad.empty, bad.to_string()


def test_guide_check_counts(checks):
    assert len(checks) >= 130
    assert (checks.status == "MATCH").sum() >= 125


def test_known_guide_differences_are_exactly_these(checks):
    got = checks[checks.status == "DIFFERS"].claim.tolist()
    assert len(got) == len(EXPECTED_DIFFERENCES), got
    for e in EXPECTED_DIFFERENCES:
        assert any(e in g for g in got), e


def test_independent_check_passes():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "independent_check.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_images_exist_and_carry_no_tool_name():
    for n in IMAGES:
        b = open(os.path.join(ROOT, "images", n + ".png"), "rb").read()
        assert len(b) > 10000 and b[:4] == b"\x89PNG", n
        assert not any(t in b for t in (b"Matplotlib", b"matplotlib", b"PDFium", b"pdfium", b"ReportLab")), n


def test_policy_pdf_is_one_page_with_clean_properties():
    b = open(os.path.join(ROOT, "credit_policy_recommendation.pdf"), "rb").read()
    assert len(re.findall(rb"/Type\s*/Page[^s]", b)) == 1
    assert b"KyRo7777" in b and b"ReportLab" not in b


def test_notebook_ran_clean():
    nb = json.load(open(os.path.join(ROOT, "loan_default_eda.ipynb"), encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 20
    for c in code:
        assert c["execution_count"] is not None
        assert not any(o["output_type"] == "error" for o in c["outputs"])
    assert nb["metadata"]["authors"][0]["name"] == "KyRo7777"


def test_readme_links_resolve():
    t = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert t.startswith("# Loan Default Analysis\n\n![")
    for target in set(re.findall(r'(?:\]\(|href="|src=")((?:images|outputs|src|tests|data)/[^")]*|[A-Za-z_./]+\.(?:md|ipynb|pdf|sh))["\)]', t)):
        assert os.path.exists(os.path.join(ROOT, target.rstrip("/"))), target
