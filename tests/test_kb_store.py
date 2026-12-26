import json
from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError

from src.kb_store import (
    KBDocument,
    KBStore,
    load_kb_directory,
    load_kb_json,
    load_kb_markdown,
)
from src.schemas import SupportResponse


class _KeywordDenseEmbedder:
    """Deterministic 3D embedder for testing the pluggable KBEmbedder protocol."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        rows: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            billing = 1.0 if "refund" in lower else 0.0
            account = 1.0 if "password" in lower else 0.0
            other = 1.0 if (billing == 0.0 and account == 0.0) else 0.0
            rows.append([billing, account, other])
        return rows


class _BadDimEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _ZeroEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 0.0, 0.0] for _ in texts]


def _sample_docs() -> list[KBDocument]:
    return [
        KBDocument(
            doc_id="billing-refunds",
            title="Refund Policy",
            section="Eligibility Window",
            category="billing",
            content=(
                "Standard refunds are eligible within 30 days of purchase. "
                "Submit the original invoice number to billing support."
            ),
        ),
        KBDocument(
            doc_id="account-reset",
            title="Password Reset",
            section="Login Help",
            category="account",
            content=(
                "Reset your password using the Forgot Password link on the login page. "
                "Check your email inbox for the reset token."
            ),
        ),
        KBDocument(
            doc_id="security-keys",
            title="API Key Rotation",
            section="Tokens",
            category="security",
            content=(
                "Rotate API keys in workspace settings under Developer Tokens. "
                "Revoke compromised keys immediately."
            ),
        ),
        KBDocument(
            doc_id="billing-invoices",
            title="Invoice Downloads",
            section="Receipts",
            category="billing",
            content=(
                "Download monthly PDF invoices from the Billing History tab "
                "in account settings."
            ),
        ),
    ]


class TestKBLoaders(unittest.TestCase):
    def test_load_kb_from_json_normalizes_metadata(self) -> None:
        payload = [
            {
                "doc_id": "refund-01",
                "title": "Refund Policy",
                "content": "Refunds are eligible within 30 days.",
                "category": "  Billing  ",
                "tags": ["Refund", " Invoice ", "refund"],
            },
            {
                "doc_id": "login-01",
                "title": "Account Recovery",
                "content": "Use the password reset link.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "faq.json"
            target.write_text(json.dumps(payload), encoding="utf-8")

            docs = load_kb_json(target)

        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0].category, "billing")
        self.assertEqual(docs[0].tags, ("refund", "invoice"))
        self.assertEqual(docs[1].category, "general")

    def test_load_kb_from_markdown_frontmatter_and_sections(self) -> None:
        markdown = (
            "---\n"
            "doc_id: billing-policy\n"
            "title: Billing Policy\n"
            "category: Billing\n"
            "tags: [refund, cancel]\n"
            "updated_at: 2026-12-26\n"
            "---\n\n"
            "## Refund Window\n"
            "Standard refunds are processed within 30 days.\n\n"
            "## Notes\n"
            "First note entry.\n\n"
            "## Notes\n"
            "Second note entry.\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "billing.md"
            target.write_text(markdown, encoding="utf-8")

            docs = load_kb_markdown(target)

        self.assertEqual(
            [d.doc_id for d in docs],
            [
                "billing-policy#refund-window",
                "billing-policy#notes",
                "billing-policy#notes-2",
            ],
        )
        self.assertTrue(all(d.category == "billing" for d in docs))
        self.assertTrue(all(d.tags == ("refund", "cancel") for d in docs))
        self.assertEqual(docs[0].section, "Refund Window")
        self.assertEqual(docs[0].updated_at, "2026-12-26")

    def test_load_kb_from_markdown_without_frontmatter(self) -> None:
        markdown = "# Account Help\n\nReset your password from account settings.\n"
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "account_help.md"
            target.write_text(markdown, encoding="utf-8")

            docs = load_kb_markdown(target)

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].doc_id, "account-help")
        self.assertEqual(docs[0].title, "Account Help")
        self.assertEqual(docs[0].category, "general")
        self.assertIsNone(docs[0].section)

    def test_load_kb_directory_ignores_unsupported_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.json").write_text(
                json.dumps(
                    [
                        {
                            "doc_id": "a1",
                            "title": "Alpha",
                            "content": "Alpha details.",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (root / "b.md").write_text(
                "# Beta\n\n## Setup\nBeta setup steps.\n", encoding="utf-8"
            )
            (root / "notes.txt").write_text("Ignore me.", encoding="utf-8")

            docs = load_kb_directory(root)

        self.assertEqual([d.doc_id for d in docs], ["a1", "b#setup"])

    def test_loaders_reject_invalid_inputs_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            with self.assertRaises(FileNotFoundError):
                load_kb_json(root / "missing.json")
            with self.assertRaises(FileNotFoundError):
                load_kb_directory(root / "missing_dir")
            with self.assertRaises(ValueError):
                load_kb_directory(root)

            dup_json = root / "dup.json"
            dup_json.write_text(
                json.dumps(
                    [
                        {"doc_id": "x", "title": "T1", "content": "C1"},
                        {"doc_id": "x", "title": "T2", "content": "C2"},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_kb_json(dup_json)

            bad_json = root / "bad.json"
            bad_json.write_text(json.dumps({"doc_id": "x"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_kb_json(bad_json)

            unclosed_md = root / "unclosed.md"
            unclosed_md.write_text("---\ntitle: Oops\nBody without end", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_kb_markdown(unclosed_md)

            with self.assertRaises(ValidationError):
                KBDocument.model_validate(
                    {"doc_id": "k", "title": "T", "content": "C", "catagory": "billing"}
                )


class TestKBStore(unittest.TestCase):
    def test_tfidf_search_ranks_gates_and_penalizes_oov_terms(self) -> None:
        store = KBStore()
        store.add_documents(_sample_docs())

        self.assertEqual(store.backend, "tfidf")
        self.assertEqual(store.categories, ("account", "billing", "security"))

        clean = store.search("refund eligibility window", top_k=3)
        noisy = store.search("refund eligibility window pizza mars", top_k=3)
        unrelated = store.search("bake neapolitan pizza dough", top_k=3)

        self.assertTrue(clean.has_sufficient_evidence)
        self.assertEqual(clean.results[0].document.doc_id, "billing-refunds")
        self.assertGreater(clean.results[0].score, 0.25)
        self.assertLess(noisy.top_score or 0.0, clean.top_score or 0.0)
        self.assertFalse(unrelated.has_sufficient_evidence)
        self.assertEqual(unrelated.results, [])
        self.assertEqual(unrelated.top_score, 0.0)

    def test_category_filter_and_citation_ref_schema_compatibility(self) -> None:
        store = KBStore()
        store.add_documents(_sample_docs())

        wrong_cat = store.search("password reset login", category="billing")
        self.assertFalse(wrong_cat.has_sufficient_evidence)
        self.assertEqual(wrong_cat.results, [])

        missing_cat = store.search("password reset", category="hr")
        self.assertFalse(missing_cat.has_sufficient_evidence)
        self.assertIsNone(missing_cat.top_score)

        right_cat = store.search("password reset login", category="  ACCOUNT  ")
        self.assertTrue(right_cat.has_sufficient_evidence)
        self.assertEqual(right_cat.category, "account")
        self.assertEqual(right_cat.results[0].document.doc_id, "account-reset")

        hit = right_cat.results[0]
        citation = hit.to_citation_ref()
        response = SupportResponse(
            action="answer",
            message="Use the Forgot Password link on the login page.",
            confidence=hit.score,
            citations=[citation],
        )
        self.assertEqual(response.citations[0].doc_id, "account-reset")
        self.assertEqual(response.citations[0].section, "Login Help")

    def test_pluggable_dense_embedder_and_atomic_errors(self) -> None:
        store = KBStore(embedder=_KeywordDenseEmbedder())
        store.add_documents(_sample_docs()[:2])

        self.assertEqual(store.backend, "dense")
        self.assertEqual(store.dimension, 3)

        hit = store.search("Need a refund", top_k=2, min_score=0.5)
        self.assertTrue(hit.has_sufficient_evidence)
        self.assertEqual(hit.results[0].document.doc_id, "billing-refunds")

        # Dimension mismatch must not mutate store state
        store._embedder = _BadDimEmbedder()
        with self.assertRaises(ValueError):
            store.add_documents(_sample_docs()[2:3])
        self.assertEqual(len(store), 2)

        with self.assertRaises(ValueError):
            store.search("refund")

        zero_store = KBStore(embedder=_ZeroEmbedder())
        with self.assertRaises(ValueError):
            zero_store.add_documents(_sample_docs()[:1])

    def test_empty_store_and_invalid_search_parameters(self) -> None:
        store = KBStore()
        empty = store.search("refund")
        self.assertFalse(empty.has_sufficient_evidence)
        self.assertIsNone(empty.top_score)

        stopword_only = store.search("the and is")
        self.assertFalse(stopword_only.has_sufficient_evidence)

        with self.assertRaises(ValueError):
            store.search("   ")
        with self.assertRaises(ValueError):
            store.search("refund", top_k=0)
        with self.assertRaises(ValueError):
            store.search("refund", min_score=1.5)


if __name__ == "__main__":
    unittest.main()