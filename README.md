# Transaction Merchant Classifier

An NLP pipeline that reads messy bank transaction descriptions and figures out which merchant you paid, what category the spending falls into, and how confident the system is about its answer.

**The problem:** Bank statements show cryptic text like `AMZN MKTP US*2K7X9` or `SQ *COSTA COFFEE` instead of clean merchant names. This project turns that noise into structured data — the kind of thing fintech companies like Monzo, Revolut, and Fable Data do at scale.

**The approach:** A three-tier classification pipeline that combines rule-based pattern matching with machine learning to balance speed, accuracy, and coverage.

---

## How It Works

```
Raw transaction text
        │
        ▼
┌─────────────────────┐
│   Text Preprocessor  │  ← Cleans prefixes, normalises formatting
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐     ✓ match
│  Tier 1: Regex Rules │ ────────────► Result (confidence: 0.95-1.0)
└─────────┬───────────┘
          │ no match
          ▼
┌─────────────────────┐     ✓ match
│  Tier 2: Fuzzy Match │ ────────────► Result (confidence: 0.70-0.94)
└─────────┬───────────┘
          │ no match
          ▼
┌─────────────────────┐     ✓ match
│  Tier 3: ML Model    │ ────────────► Result (confidence: 0.00-0.93)
└─────────┬───────────┘
          │ no match
          ▼
     Unclassified
  (flagged for review)
```

### Tier 1 — Regex Rules (fast and precise)
A library of 100+ regex patterns for known UK merchants. If the text matches a known pattern, the system returns the answer immediately with high confidence. Handles all the common quirks of bank statement text:
- Truncated names: `SAINSBURYS S/MKT` → Sainsbury's
- Platform prefixes: `SQ *COSTA COFFEE` → Costa Coffee
- URL formats: `NETFLIX.COM 866-579-7172` → Netflix
- Reference codes: `TESCO STORES 2791` → Tesco

### Tier 2 — Fuzzy String Matching (handles the near-misses)
Uses approximate string matching (via the rapidfuzz library) to catch misspellings, OCR errors, and unusual formatting that the regex rules miss. Compares the transaction text against all known merchant names and returns the closest match if the similarity score is high enough.

### Tier 3 — ML Zero-Shot Classification (catches everything else)
For transactions that neither regex nor fuzzy matching can identify, a pre-trained language model (facebook/bart-large-mnli) classifies the text into spending categories. It won't always name the specific merchant, but it can tell whether you spent money on food, transport, subscriptions, etc.

### Non-Merchant Detection
The system also identifies transactions that aren't merchant purchases — bank fees, interest payments, standing orders, ATM withdrawals, and foreign transaction charges — so these don't get incorrectly labelled as spending.

---

## Example Output

```json
{
    "original_text": "AMZN MKTP US*2K7X9",
    "merchant_name": "Amazon",
    "category": "Online Retail",
    "sub_category": "General Marketplace",
    "confidence": 0.97,
    "method": "regex_rule",
    "is_merchant": true
}
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/QB-Data/Transaction-Merchant-Classifier.git
cd Transaction-Merchant-Classifier

python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the classifier

```bash
# Classify all 520 sample transactions (fast mode — no ML model needed)
python main.py --no-ml

# Classify with the ML tier enabled (downloads ~1.6GB model on first run)
python main.py

# Classify a single transaction
python main.py --text "AMZN MKTP US*2K7X9"

# Classify your own CSV file (needs a 'description' column)
python main.py --input your_transactions.csv --no-ml

# See every classification result
python main.py --no-ml --verbose
```

### 3. View results

After running, check the `output/` folder:
- `results.json` — Full classification for every transaction
- `summary.csv` — Flat table you can open in Excel
- `metrics.json` — Pipeline performance numbers

---

## Project Structure

```
transaction-merchant-classifier/
├── data/
│   ├── merchants_db.json          # 100+ merchant patterns and metadata
│   ├── sample_transactions.csv    # 520 realistic UK bank transactions
│   └── categories.json            # Spending category definitions
├── src/
│   ├── pipeline.py                # Main orchestrator — runs all 3 tiers
│   ├── regex_engine.py            # Tier 1: regex pattern matching
│   ├── fuzzy_matcher.py           # Tier 2: fuzzy string matching
│   ├── ml_classifier.py           # Tier 3: zero-shot ML classification
│   ├── preprocessor.py            # Text cleaning and normalisation
│   ├── merchant_database.py       # Loads and manages merchant DB
│   └── utils.py                   # Result objects, metrics, helpers
├── tests/                         # pytest test suite
├── notebooks/
│   └── exploration.ipynb          # Interactive analysis notebook
├── output/                        # Generated results (gitignored)
├── main.py                        # CLI entry point
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Design Decisions

| Decision | Reasoning |
|---|---|
| **Three tiers instead of ML-only** | Rule-based matching is faster and more precise for known merchants. ML is powerful but slower and less predictable — it's best reserved for the unknowns. |
| **Regex as the first check** | Bank transaction text follows predictable patterns. Using ML to match "AMZN" to "Amazon" would be like using a sledgehammer to hang a picture frame. |
| **Zero-shot classification** | No labelled training data is needed. The model understands natural language categories out of the box, which makes it easy to add new categories without retraining. |
| **Confidence scores on everything** | Not every prediction is equally trustworthy. Confidence scores let you set thresholds — auto-accept high-confidence results, send low-confidence ones to a human reviewer. |
| **Non-merchant detection** | Bank fees, interest, and transfers aren't spending. Misclassifying them would skew any financial analysis, so the system flags them separately. |

---

## How This Would Scale in Production

This pipeline is designed as a demonstration, but the architecture translates well to real-world scale:

- **Regex and fuzzy matching** are fast — thousands of transactions per second on a single core
- **ML inference** can be batched and run on GPU for higher throughput
- **The merchant database** is a simple JSON file that can be swapped for a database lookup in production
- **New merchants** can be added to `merchants_db.json` without touching any code or retraining models
- **Low-confidence predictions** would be routed to a human review queue, creating a feedback loop to improve the system over time

---

## Tech Stack

| Tool | What it does |
|---|---|
| **Python 3.10+** | Core language |
| **rapidfuzz** | Fast fuzzy string matching for Tier 2 |
| **transformers** | Hugging Face library for the zero-shot ML model (Tier 3) |
| **pandas** | Data loading and analysis |
| **pytest** | Test framework |

---

## Future Improvements

- Add a web UI (Flask/Streamlit) for interactive classification
- Build a feedback loop — let users correct mistakes to improve the regex database
- Add merchant logo lookup and enrichment
- Support international transaction formats (not just UK)
- Implement caching for repeated transaction patterns
- Add batch parallelism for large-scale processing
- Train a custom classifier on labelled transaction data for higher accuracy

---

## Licence

MIT
