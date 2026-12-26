# ShieldDesk — Guardrailed RAG Support Engine

**ShieldDesk** is a lightweight, policy-enforced customer support assistant designed around strict input/output guardrails, PII redaction, grounded knowledge-base retrieval, and deterministic human-escalation routing.

## Key Features

- **Strict Pydantic v2 Contracts (`src/schemas.py`):** Validates every incoming query and enforces action-level invariants on responses (`answer`, `escalate`, `refuse`) with `extra="forbid"`.
- **Input Safety & PII Redaction (`src/guardrails.py`):** Applies NFKC Unicode normalization and zero-width character stripping before scanning for prompt injection attempts (instruction override, prompt exfiltration, role hijacking, delimiter spoofing, secret exfiltration) and masking emails, phone numbers, and Luhn-valid payment cards.
- **Category-Filtered Knowledge Base (`src/kb_store.py`):** Loads and validates FAQ/SOP documents from JSON arrays and Markdown files (with optional frontmatter and `##` section splitting), applies category metadata pre-filtering before ranking, ships with a zero-dependency smooth TF-IDF cosine scorer (with OOV query-norm penalization), supports pluggable dense embeddings via the `KBEmbedder` protocol, and enforces `min_score` confidence gating.
- **Validated Generation & Handoff (`src/responder.py`):** Planned LLM response validator with prompt-leakage checks and automatic escalation ticket creation.
- **Red-Team Evaluation & CLI (`eval/`, `src/app.py`):** Planned adversarial test runner and interactive terminal interface.

## Architecture

```text
User Message ─▶ Pydantic Request Schema ─▶ Normalize (NFKC + Zero-Width)
                                                    │
                                       PII Redactor + Injection Scanner
                                                    │
                                     ┌──────────────┴──────────────┐
                                 [Blocked]                    [Allowed]
                                     ▼                             ▼
                            Structured Refusal       Category Pre-Filter + KBStore
                                                                   │
                                                            [Score >= Min]
                                                                   ▼
                                                      Validated Answer / Escalate
```

## Quickstart

### 1. Clone & Set Up Environment
```bash
git clone [https://github.com/MURIFA/support-chatbot-guardrails.git](https://github.com/MURIFA/support-chatbot-guardrails.git)
cd support-chatbot-guardrails
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Load & Query a Knowledge Base
```python
from src.guardrails import InputGuardrail
from src.kb_store import KBStore

store = KBStore.from_directory("./kb_docs")
guard = InputGuardrail()

report = guard.inspect("How do I request a refund for my invoice?")
if not report.blocked:
    outcome = store.search(report.sanitized_text, category="billing", top_k=3)
    for hit in outcome.results:
        print(hit.to_citation_ref(), f"score={hit.score:.3f}")
```

### 4. Supported Markdown KB Format
```markdown
---
doc_id: billing-policy
title: Billing Policy
category: billing
tags: [refund, invoice]
updated_at: 2026-12-26
---

## Refund Window
Standard refunds are eligible within 30 days of purchase.
```

### 5. Run the Test Suite
```bash
python -m unittest discover -s tests -v
```

## Project Layout

```text
support-chatbot-guardrails/
├── src/
│   ├── schemas.py      # Strict Pydantic v2 request/response and ticket contracts
│   ├── guardrails.py   # Prompt-injection scanner and PII redaction layer
│   └── kb_store.py     # JSON/Markdown loaders, category filtering, TF-IDF & KBEmbedder
├── tests/              # Offline unit tests for schemas, guardrails, and KB retrieval
├── requirements.txt
└── README.md
```

## Benchmarks

Empirical defense, validation, and latency metrics (to be populated after adding the evaluation suite):

| Metric | Target Focus | Score |
| :--- | :--- | :---: |
| Prompt Injection Block Rate | Adversarial attack suite | — |
| Benign False-Positive Rate | Standard support queries | — |
| Output Schema Compliance | Validated Pydantic responses | — |
| Avg Guardrail Latency (ms) | Input inspection overhead | — |