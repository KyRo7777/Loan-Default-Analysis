"""Render page 1 of credit_policy_recommendation.pdf to images/credit_policy_page.png (for the README gallery)."""
import os
import pypdfium2 as pdfium

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pdf = pdfium.PdfDocument(os.path.join(ROOT, "credit_policy_recommendation.pdf"))
assert len(pdf) == 1
img = pdf[0].render(scale=1.7).to_pil()
img.save(os.path.join(ROOT, "images", "credit_policy_page.png"))
print("saved credit_policy_page.png", img.size)
