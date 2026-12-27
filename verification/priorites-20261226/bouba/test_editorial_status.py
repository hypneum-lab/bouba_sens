import os
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "docs/paper/main.tex"
PDF = Path(os.environ.get("BOUBA_PDF", str(PAPER.with_suffix(".pdf"))))


class CurrentStatusTests(unittest.TestCase):
    def check_verdict(self, text):
        normalized = re.sub(r"\s+", " ", text)
        for claim in (
            "further confirming its architectural-invariant status",
            "B-3 passes in every world",
            "B-3 PASS 3/3",
            "the codebook must stay plastic",
            "freezing it destroys the Amedi",
            "The verdict is B-2 Null",
            "The B-2 verdict stays Null",
            "Codebook-freeze destroys the B-1 peak",
            "A Pre-Registered Benchmark for Cross-Modal",
        ):
            self.assertFalse(claim in normalized, claim)

    def test_no_other_section_reinstates_the_claim(self):
        self.check_verdict(PAPER.read_text())

    def test_paper_synthesis_withdraws_stale_claims(self):
        text = PAPER.read_text()
        self.assertTrue(
            "produces a positive B-1 peak of practical significance" not in text,
            "the obsolete practical B-1 claim remains in the manuscript",
        )
        self.assertTrue(
            "B-3 is always positive and" not in text,
            "the obsolete architectural B-3 claim remains in the manuscript",
        )
        normalized = re.sub(r"\s+", " ", text)
        for statement in (
            "B-1 as non-test",
            "B-2 as non-test or not measurable",
            "no lesion effect is detected",
        ):
            self.assertTrue(statement in normalized, f"missing paper statement: {statement}")

    def test_osf_registration_is_attributed_to_dream(self):
        text = re.sub(r"\s+", " ", PAPER.read_text().casefold())
        self.assertTrue("no bouba\\_sens hypothesis is registered on osf" in text, "registration correction missing")
        self.assertTrue("dream-of-kiki h1--h4 only" in text, "OSF DOI attribution missing")
        contributing = (ROOT / "CONTRIBUTING.md").read_text()
        self.assertTrue("locked (OSF amendment v0.6)" not in contributing)
        self.assertTrue("git-dated" in contributing, "local registration status missing")

    def test_live_project_status_matches_review(self):
        readme = (ROOT / "README.md").read_text()
        self.assertTrue("## Three testable invariants" not in readme)
        self.assertTrue("non-tests in that regime" in readme, "B-1 qualification missing")
        self.assertTrue("non-test / not measurable" in readme.casefold(), "B-2 qualification missing")
        self.assertTrue("no lesion effect" in readme, "B-3 current verdict missing")

    def test_superseded_draft_labels_old_claims(self):
        draft = (ROOT / "docs/paper/paper-v0.1-draft.md").read_text()
        self.assertTrue("Superseded draft" in draft, "historical draft banner missing")
        self.assertTrue("current verdicts and registration" in draft, "draft points to current record missing")

    def test_rendered_pdf_contains_updated_status(self):
        if not PDF.exists():
            self.skipTest("build the review PDF before checking its extracted text")
        text = subprocess.check_output(
            ["pdftotext", "-layout", str(PDF), "-"], text=True
        )
        text = re.sub(r"\s+", " ", text)
        self.check_verdict(text)
        first_page = subprocess.check_output(
            ["pdftotext", "-f", "1", "-l", "1", str(PDF), "-"], text=True
        ).casefold()
        self.assertTrue("paper under double-blind review" not in first_page)
        self.assertTrue("clément saillant" in first_page, "unsubmitted author block missing")
        for statement in (
            "B-1 as non-test",
            "B-2 as non-test or not measurable",
            "no lesion effect is detected",
            "dream-of-kiki H1–H4 only",
        ):
            self.assertTrue(statement in text, f"missing rendered PDF statement: {statement}")


if __name__ == "__main__":
    unittest.main()
