# Bank Statement OCR With Local Ollama

This repo uses a local Ollama model to OCR a PDF bank statement and turn the OCR output into transaction CSVs.

The flow in [`main.py`](/main.py) is:

1. Render each PDF page to an image.
2. Send the page image to Ollama for OCR.
3. Save the OCR output as markdown.
4. Parse transaction rows from the OCR markdown into a CSV.
5. Optionally run a categorization pass on the transaction CSV.

## Requirements

- Python 3
- Ollama installed locally: <https://ollama.com/download>
- A model available in Ollama
- Python dependencies from [`requirements.txt`](requirements.txt)

Install the Python dependency:

```bash
python3 -m pip install -r requirements.txt
```

Pull the model you want to use. Example:

```bash
ollama pull qwen3.5:4b
```

By default the script talks to Ollama at `http://127.0.0.1:11434`.

## Basic Usage

Run OCR and extract the transaction CSV:

```bash
python3 main.py 20260226-statements-4617-.pdf \
  --model qwen3.5:4b \
  --timeout 420 \
  --stream \
  --output ocr_output_full_rtx_5.md
```

This writes:

- OCR markdown to `ocr_output_full_rtx_5.md`
- extracted transactions to `ocr_output_full_rtx_5_transactions.csv`

The transaction CSV format is:

```csv
date,description,amount,balance,type
```

## Categorization

Add `--categorize` to run a third pass that takes the extracted transactions CSV, asks the model to assign a budgeting category, validates that the original transaction fields were not changed, then writes a categorized CSV.

Example:

```bash
python3 main.py 20260226-statements-4617-.pdf \
  --model qwen3.5:4b \
  --timeout 420 \
  --stream \
  --output ocr_output_full_rtx_5.md \
  --categorize
```

This also writes:

- `ocr_output_full_rtx_5_categorized.csv`

The categorized CSV format is:

```csv
date,description,amount,balance,type,category
```

Rows are sorted by category and then from largest to smallest amount within each category.

## Custom Categories

The script has a built-in list of common budgeting categories, but you can override it with `--categories`.

Comma-separated example:

```bash
python3 main.py statement.pdf \
  --model qwen3.5:4b \
  --output ocr_output.md \
  --stream \
  --categorize \
  --categories income,housing,groceries,dining,transportation,shopping,subscriptions,fees,other
```

JSON array example:

```bash
python3 main.py statement.pdf \
  --model qwen3.5:4b \
  --output ocr_output.md \
  --stream \
  --categorize \
  --categories '["income","housing","groceries","dining","transportation","shopping","subscriptions","fees","other"]'
```

If `other` is missing, the script adds it automatically.

## Categorization Rules

During `--categorize`, the script also reads [`rules.md`](rules.md) by default.

Format:

```text
contains: text to match => category
contains: text to match && amount > 1000 => category
```

Example:

```text
contains: amazon => shopping
contains: publix => groceries
contains: uber => transportation
contains: Andrew && amount > 1000 => rent
```

Supported rule conditions:

- `contains: some text`
- `amount > 1000`
- `amount >= 1000`
- `amount <= 50`

Combine multiple conditions with `&&`. `contains:` checks are case-insensitive substring matches against the transaction description. `amount` comparisons use the absolute dollar value of the transaction. Blank lines and lines starting with `#` are ignored.

If a rule matches, that category is applied deterministically in code and overrides the model output.

If a rule uses a category that is not in the built-in category list or `--categories`, that category is added automatically for the categorization run.

Use `--rules-file` to point to a different rules file.

## Useful Flags

- `--output`: path for the OCR markdown output
- `--transactions-csv`: custom path for the extracted transaction CSV
- `--categorized-csv`: custom path for the categorized transaction CSV
- `--categorize`: enable the categorization pass
- `--categories`: override the category list used by `--categorize`
- `--rules-file`: path to the categorization rules file
- `--postprocess-model`: use a different model for categorization
- `--start-page`: start OCR from a specific 1-based page
- `--max-pages`: limit how many pages to OCR
- `--workers`: OCR multiple pages in parallel
- `--stream`: stream model output to stderr while processing
- `--think`: enable model reasoning mode
- `--base-url`: point to a non-default Ollama server
- `--skip-postprocess`: only write the OCR markdown and skip CSV generation

## Notes

- Transaction extraction is deterministic after OCR. The script reads markdown table rows from the OCR output and converts them directly into CSV.
- Categorization is the only post-OCR step that currently uses the model.
- If the OCR output does not contain readable transaction table rows, transaction CSV extraction will fail and only the OCR markdown will remain available.
