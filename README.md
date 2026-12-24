# ShieldDesk — Guardrailed RAG Support Engine

**ShieldDesk** is a lightweight, policy-enforced customer support assistant designed around strict input/output guardrails, PII redaction, grounded knowledge-base retrieval, and deterministic human-escalation routing.

## Key Features

- **Strict Pydantic v2 Contracts (`src/schemas.py`):** Validates every incoming query and enforces action-level invariants on responses (`answer`, `escalate`, `refuse`) with `extra="forbid"`.
- **Input Safety & PII Redaction (`src/guardrails.py`):** Applies NFKC Unicode normalization and zero-width character stripping before scanning for prompt injection attempts (instruction override, prompt exfiltration, role hijacking, delimiter spoofing, secret exfiltration) and masking emails, phone numbers, and Luhn-valid payment cards.
- **Grounded KB Retrieval (`src/kb_store.py`):** Planned knowledge-base loader and threshold-gated retriever supporting category filtering.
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
                            Structured Refusal          KB Retrieval + LLM Gate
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

### 3. Run the Test Suite
```bash
python -m unittest discover -s tests -v
```

## Project Layout

```text
support-chatbot-guardrails/
├── src/
│   ├── schemas.py      # Strict Pydantic v2 request/response and ticket contracts
│   └── guardrails.py   # Prompt-injection scanner and PII redaction layer
├── tests/              # Offline unit tests for schemas and input guardrails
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