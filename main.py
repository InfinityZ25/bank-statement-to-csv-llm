#!/usr/bin/env python3
"""OCR a PDF with a local Ollama vision model by sending page images."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from decimal import Decimal, InvalidOperation
import json
import re
import sys
import threading
import time
from io import StringIO
from pathlib import Path
from typing import Callable
from urllib import error, request

DEFAULT_PROMPT = (
    "OCR this document page. Return all visible text exactly as it appears. "
    "Preserve structure and line breaks. Use markdown for tables and lists only. "
    "Do not summarize and do not add commentary. "
    "Return plain markdown only, without wrapping the answer in code fences."
)

DEFAULT_BUDGET_CATEGORIES = [
    "income",
    "transfer",
    "housing",
    "utilities",
    "groceries",
    "dining",
    "transportation",
    "gas",
    "shopping",
    "entertainment",
    "health",
    "insurance",
    "debt",
    "subscriptions",
    "travel",
    "education",
    "personal_care",
    "cash",
    "fees",
    "taxes",
    "gifts",
    "savings",
    "other",
]

TRANSACTION_FIELDS = ["date", "description", "amount", "balance", "type"]
CATEGORIZED_TRANSACTION_FIELDS = TRANSACTION_FIELDS + ["category"]
CATEGORY_ASSIGNMENT_FIELDS = ["row_id", "category"]
DEFAULT_CATEGORIZATION_BATCH_SIZE = 25
DEFAULT_RULES_PATH = Path("rules.md")
AMOUNT_RULE_RE = re.compile(r"^amount\s*(<=|>=|==|=|<|>)\s*(-?\$?[\d,]+(?:\.\d+)?)$", re.IGNORECASE)


def pdf_page_to_jpeg_bytes(page, dpi: int) -> bytes:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return pix.tobytes("jpeg")


def ollama_chat(
    messages: list[dict[str, object]],
    model: str,
    base_url: str,
    timeout: float,
    stream: bool,
    think: bool,
    token_callback: Callable[[str], None] | None = None,
) -> str:
    payload = {
        "model": model,
        "stream": stream,
        "think": think,
        "messages": messages,
        "options": {"temperature": 0},
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            if not stream:
                body = json.loads(resp.read().decode("utf-8"))
                try:
                    return body["message"]["content"].strip()
                except (TypeError, KeyError) as exc:
                    raise RuntimeError(f"Unexpected Ollama response: {body}") from exc

            chunks = []
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                body = json.loads(line)
                token = body.get("message", {}).get("content", "")
                if token:
                    chunks.append(token)
                    if token_callback is not None:
                        token_callback(token)
                    else:
                        print(token, end="", file=sys.stderr, flush=True)
                if body.get("done"):
                    break
            if token_callback is None:
                print("", file=sys.stderr, flush=True)
            return "".join(chunks).strip()
    except error.HTTPError as exc:
        body_text = ""
        try:
            body_text = exc.read().decode("utf-8", errors="replace")
            body_json = json.loads(body_text)
            msg = body_json.get("error", body_text)
        except (ValueError, TypeError):
            msg = body_text or str(exc)
        raise RuntimeError(
            f"Ollama request failed ({exc.code}) at {base_url.rstrip('/')}/api/chat: {msg}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {base_url}. Is it running? ({exc})"
        ) from exc


def ocr_image_with_ollama(
    image_bytes: bytes,
    model: str,
    prompt: str,
    base_url: str,
    timeout: float,
    stream: bool,
    think: bool,
    token_callback: Callable[[str], None] | None = None,
) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    messages: list[dict[str, object]] = [
        {"role": "user", "content": prompt, "images": [encoded]}
    ]
    return ollama_chat(
        messages=messages,
        model=model,
        base_url=base_url,
        timeout=timeout,
        stream=stream,
        think=think,
        token_callback=token_callback,
    )


def build_output(parts: list[str], start_page: int) -> str:
    sections = []
    for idx, text in enumerate(parts, start=1):
        source_page = start_page + idx - 1
        sections.append(f"## Page {source_page}\n\n{text}".strip())
    return "\n\n---\n\n".join(sections) + "\n"


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned

    lines = cleaned.splitlines()
    if len(lines) < 2:
        return cleaned

    if lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def extract_csv_from_response(text: str) -> str:
    cleaned = strip_code_fences(text).strip()
    lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""

    for i, line in enumerate(lines):
        if "," in line and "date" in line.lower() and "description" in line.lower():
            return "\n".join(lines[i:]).strip() + "\n"
    return ""


def parse_csv_rows(text: str, expected_fields: list[str]) -> list[dict[str, str]]:
    cleaned = strip_code_fences(text).strip()
    if not cleaned:
        raise ValueError("No CSV content found")

    reader = csv.DictReader(StringIO(cleaned))
    if reader.fieldnames != expected_fields:
        raise ValueError(
            f"Unexpected CSV header: {reader.fieldnames!r}; expected {expected_fields!r}"
        )

    rows: list[dict[str, str]] = []
    for row in reader:
        normalized = {
            field: (row.get(field, "") or "").strip() for field in expected_fields
        }
        if not any(normalized.values()):
            continue
        rows.append(normalized)
    return rows


def build_csv(rows: list[dict[str, str]], fieldnames: list[str]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row[field] for field in fieldnames})
    return buffer.getvalue()


def resolve_categories(raw_categories: str | None) -> list[str]:
    if raw_categories is None:
        return list(DEFAULT_BUDGET_CATEGORIES)

    cleaned = raw_categories.strip()
    if not cleaned:
        raise ValueError("--categories cannot be empty")

    if cleaned.startswith("["):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list) or not all(
            isinstance(item, str) for item in parsed
        ):
            raise ValueError("--categories JSON must be an array of strings")
        categories = [item.strip() for item in parsed if item.strip()]
    else:
        categories = [item.strip() for item in cleaned.split(",") if item.strip()]

    deduped = list(dict.fromkeys(categories))
    if not deduped:
        raise ValueError("No valid categories were provided")
    if "other" not in deduped:
        deduped.append("other")
    return deduped


def parse_rule_condition(
    condition_text: str,
    *,
    rules_path: Path,
    line_number: int,
) -> dict[str, object]:
    condition = condition_text.strip()
    if not condition:
        raise ValueError(
            f"Invalid rule in {rules_path} on line {line_number}: empty condition."
        )

    if condition.lower().startswith("contains:"):
        needle = condition.split(":", 1)[1].strip()
        if not needle:
            raise ValueError(
                f"Invalid rule in {rules_path} on line {line_number}: "
                "contains condition must include text to match."
            )
        return {"kind": "contains", "value": needle}

    amount_match = AMOUNT_RULE_RE.match(condition)
    if amount_match:
        operator, raw_amount = amount_match.groups()
        normalized = normalize_money(raw_amount)
        if normalized is None:
            raise ValueError(
                f"Invalid rule in {rules_path} on line {line_number}: "
                f"bad amount comparison {condition_text!r}."
            )
        return {"kind": "amount", "operator": operator, "value": Decimal(normalized)}

    raise ValueError(
        f"Invalid rule in {rules_path} on line {line_number}: {condition_text!r}. "
        "Supported conditions are `contains: text` and `amount > 1000` style comparisons."
    )


def load_category_rules(rules_path: Path) -> list[dict[str, object]]:
    if not rules_path.exists():
        return []

    rules: list[dict[str, object]] = []
    for line_number, raw_line in enumerate(
        rules_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=>" not in line:
            raise ValueError(
                f"Invalid rule in {rules_path} on line {line_number}: {raw_line!r}. "
                "Expected format: contains: some text => category"
            )

        left, right = line.split("=>", 1)
        category = right.strip()
        if not left.strip() or not category:
            raise ValueError(
                f"Invalid rule in {rules_path} on line {line_number}: {raw_line!r}. "
                "Both rule conditions and category are required."
            )
        condition_parts = [part.strip() for part in left.split("&&")]
        conditions = [
            parse_rule_condition(
                part,
                rules_path=rules_path,
                line_number=line_number,
            )
            for part in condition_parts
        ]
        rules.append(
            {
                "conditions": conditions,
                "category": category,
                "raw": line,
            }
        )

    return rules


def validate_category_rules(
    rules: list[dict[str, object]],
    categories: list[str],
) -> None:
    allowed_categories = set(categories)
    invalid = sorted(
        {
            str(rule["category"])
            for rule in rules
            if str(rule["category"]) not in allowed_categories
        }
    )
    if invalid:
        raise ValueError(
            "rules.md contains categories not present in the active category list: "
            + ", ".join(invalid)
        )


def merge_rule_categories(
    categories: list[str],
    rules: list[dict[str, object]],
) -> list[str]:
    merged = list(categories)
    for rule in rules:
        category = str(rule["category"])
        if category not in merged:
            merged.append(category)
    return merged


def format_rule_condition(condition: dict[str, object]) -> str:
    if condition["kind"] == "contains":
        return f'description contains "{condition["value"]}"'
    return f'amount {condition["operator"]} {Decimal(condition["value"]):.2f}'


def format_rules_for_prompt(rules: list[dict[str, object]]) -> str:
    if not rules:
        return ""

    lines = [
        "Rows matching these deterministic user rules were already assigned before this step:"
    ]
    for rule in rules:
        conditions = " and ".join(
            format_rule_condition(condition)
            for condition in rule["conditions"]
        )
        lines.append(f"- If {conditions}, category = {rule['category']}")
    return "\n".join(lines)


def amount_condition_matches(
    amount_text: str,
    operator: str,
    rule_amount: Decimal,
) -> bool:
    amount = abs(Decimal(amount_text))
    if operator == ">":
        return amount > rule_amount
    if operator == ">=":
        return amount >= rule_amount
    if operator == "<":
        return amount < rule_amount
    if operator == "<=":
        return amount <= rule_amount
    return amount == rule_amount


def match_rule_category(
    transaction: dict[str, str],
    rules: list[dict[str, object]],
) -> str | None:
    description_lower = transaction["description"].lower()
    for rule in rules:
        matched = True
        for condition in rule["conditions"]:
            if condition["kind"] == "contains":
                if str(condition["value"]).lower() not in description_lower:
                    matched = False
                    break
            elif condition["kind"] == "amount":
                if not amount_condition_matches(
                    transaction["amount"],
                    str(condition["operator"]),
                    Decimal(condition["value"]),
                ):
                    matched = False
                    break
        if matched:
            return str(rule["category"])
    return None


def parse_markdown_table_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return None
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    if len(cells) != 4:
        return None
    return cells


def is_markdown_alignment_row(cells: list[str]) -> bool:
    return all(cell and set(cell) <= {":", "-"} for cell in cells)


def normalize_money(value: str) -> str | None:
    cleaned = value.strip().replace("$", "").replace(",", "")
    if not cleaned:
        return None
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = f"-{cleaned[1:-1]}"
    try:
        amount = Decimal(cleaned)
    except InvalidOperation:
        return None
    return f"{amount:.2f}"


def infer_transaction_type(description: str, amount_text: str) -> str:
    description_lower = description.lower()
    amount = Decimal(amount_text)

    if amount >= 0:
        if "transfer" in description_lower or "zelle payment from" in description_lower:
            return "transfer"
        if "payment received" in description_lower:
            return "payment"
        if "deposit" in description_lower or "payroll" in description_lower:
            return "deposit"
        return "credit"

    if re.search(r"\bfee\b", description_lower):
        return "fee"
    if "transfer" in description_lower or "zelle payment to" in description_lower:
        return "transfer"
    if "payment" in description_lower:
        return "payment"
    return "debit"


def extract_transactions_from_ocr(ocr_text: str) -> list[dict[str, str]]:
    transactions: list[dict[str, str]] = []

    for raw_line in ocr_text.splitlines():
        cells = parse_markdown_table_row(raw_line)
        if cells is None or is_markdown_alignment_row(cells):
            continue

        date, description, amount_raw, balance_raw = cells
        if date.lower() == "date" or description.lower() == "description":
            continue
        if not re.fullmatch(r"\d{2}/\d{2}", date):
            continue
        if not description:
            continue

        amount = normalize_money(amount_raw)
        balance = normalize_money(balance_raw)
        if amount is None or balance is None:
            continue

        transactions.append(
            {
                "date": date,
                "description": description,
                "amount": amount,
                "balance": balance,
                "type": infer_transaction_type(description, amount),
            }
        )

    return transactions


def build_transactions_csv(transactions: list[dict[str, str]]) -> str:
    return build_csv(transactions, TRANSACTION_FIELDS)


def build_rows_for_categorization(
    transactions: list[dict[str, str]],
) -> list[dict[str, str]]:
    return [
        {"row_id": str(index), **transaction}
        for index, transaction in enumerate(transactions, start=1)
    ]


def build_categorization_prompt(
    batch_csv: str,
    categories: list[str],
    rules: list[dict[str, object]],
) -> str:
    categories_text = ", ".join(categories)
    rules_text = format_rules_for_prompt(rules)
    prompt = (
        "You are categorizing bank transactions for budgeting.\n"
        "Return CSV only with this exact header:\n"
        "row_id,category\n"
        "Rules:\n"
        "- Keep every input row exactly once.\n"
        "- Return the same row_id values from the input.\n"
        f"- category must be one of: {categories_text}.\n"
        "- Use the most likely budgeting category from the description and amount.\n"
        "- If uncertain, use other.\n"
        "- Do not add commentary, markdown, or code fences.\n\n"
    )
    if rules_text:
        prompt += f"{rules_text}\n\n"
    prompt += f"Input CSV:\n{batch_csv}"
    return prompt


def validate_category_assignments(
    candidate_csv: str,
    batch_rows: list[dict[str, str]],
    categories: list[str],
) -> dict[str, str]:
    assignment_rows = parse_csv_rows(candidate_csv, CATEGORY_ASSIGNMENT_FIELDS)
    if len(assignment_rows) != len(batch_rows):
        raise ValueError(
            f"Expected {len(batch_rows)} categorized rows, got {len(assignment_rows)}"
        )

    allowed_categories = set(categories)
    expected_ids = {row["row_id"] for row in batch_rows}
    seen_ids: set[str] = set()
    assignments: dict[str, str] = {}

    for row in assignment_rows:
        if row["category"] not in allowed_categories:
            raise ValueError(f"Invalid category: {row['category']!r}")
        row_id = row["row_id"]
        if row_id not in expected_ids:
            raise ValueError(f"Unexpected row_id: {row_id!r}")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate row_id: {row_id!r}")
        seen_ids.add(row_id)
        assignments[row_id] = row["category"]

    if seen_ids != expected_ids:
        raise ValueError(
            "Categorized CSV did not return exactly the input row IDs"
        )

    return assignments


def request_category_assignments_with_retries(
    *,
    batch_rows: list[dict[str, str]],
    categories: list[str],
    rules: list[dict[str, object]],
    model: str,
    base_url: str,
    timeout: float,
    stream: bool,
    think: bool,
    token_callback: Callable[[str], None] | None,
    max_attempts: int = 3,
) -> dict[str, str]:
    batch_csv = build_csv(
        batch_rows,
        ["row_id", *TRANSACTION_FIELDS],
    )
    prompt = build_categorization_prompt(batch_csv, categories, rules)
    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": "You are a precise CSV classification assistant.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]
    last_error = ""
    last_response = ""

    for attempt in range(1, max_attempts + 1):
        raw = ollama_chat(
            messages=messages,
            model=model,
            base_url=base_url,
            timeout=timeout,
            stream=stream,
            think=think,
            token_callback=token_callback,
        )
        last_response = raw
        try:
            return validate_category_assignments(raw, batch_rows, categories)
        except ValueError as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response was invalid. "
                        "Return only CSV with this exact header:\n"
                        "row_id,category\n"
                        f"Valid categories: {', '.join(categories)}.\n"
                        "Return every input row_id exactly once and do not add extra columns."
                    ),
                }
            )
            if stream:
                print(
                    f"\n[retry] Categorized CSV invalid on attempt {attempt}: {exc}",
                    file=sys.stderr,
                )

    raise RuntimeError(
        "Model did not return valid categorized CSV after retries. "
        f"Last validation error: {last_error}. "
        f"Last response preview: {last_response[:300]!r}"
    )


def chunk_rows(
    rows: list[dict[str, str]],
    batch_size: int,
) -> list[list[dict[str, str]]]:
    return [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]


def categorize_transactions(
    *,
    transactions: list[dict[str, str]],
    categories: list[str],
    rules: list[dict[str, object]],
    model: str,
    base_url: str,
    timeout: float,
    stream: bool,
    think: bool,
    token_printer_factory: Callable[[str], Callable[[str], None]] | None,
    batch_size: int = DEFAULT_CATEGORIZATION_BATCH_SIZE,
) -> list[dict[str, str]]:
    rows_with_ids = build_rows_for_categorization(transactions)
    assignments_by_id: dict[str, str] = {}
    unmatched_rows: list[dict[str, str]] = []

    for row in rows_with_ids:
        matched_category = match_rule_category(row, rules)
        if matched_category is not None:
            assignments_by_id[row["row_id"]] = matched_category
        else:
            unmatched_rows.append(row)

    batches = chunk_rows(unmatched_rows, batch_size)

    for batch_index, batch_rows in enumerate(batches, start=1):
        label = f"Categorize {batch_index}/{len(batches)}"
        token_callback = (
            token_printer_factory(label)
            if stream and token_printer_factory is not None
            else None
        )
        assignments = request_category_assignments_with_retries(
            batch_rows=batch_rows,
            categories=categories,
            rules=rules,
            model=model,
            base_url=base_url,
            timeout=timeout,
            stream=stream,
            think=think,
            token_callback=token_callback,
        )
        assignments_by_id.update(assignments)

    categorized_rows: list[dict[str, str]] = []
    for row in rows_with_ids:
        categorized_rows.append(
            {
                field: row[field]
                for field in TRANSACTION_FIELDS
            }
            | {"category": assignments_by_id[row["row_id"]]}
        )
    return categorized_rows


def sort_categorized_rows(
    rows: list[dict[str, str]],
    categories: list[str],
) -> list[dict[str, str]]:
    category_order = {category: index for index, category in enumerate(categories)}

    def sort_key(row: dict[str, str]) -> tuple[int, Decimal, Decimal, str, str]:
        amount = Decimal(row["amount"])
        return (
            category_order.get(row["category"], len(categories)),
            -abs(amount),
            -amount,
            row["date"],
            row["description"].lower(),
        )

    return sorted(rows, key=sort_key)


def format_duration(seconds: float) -> str:
    return f"{seconds:.1f}s"


def ocr_page_from_pdf(
    pdf_path: Path,
    page_idx: int,
    dpi: int,
    model: str,
    prompt: str,
    base_url: str,
    timeout: float,
    stream: bool,
    think: bool,
    token_callback: Callable[[str], None] | None = None,
) -> tuple[int, str, float]:
    import fitz  # PyMuPDF

    page_start = time.perf_counter()
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(page_idx)
        img = pdf_page_to_jpeg_bytes(page, dpi=dpi)
    text = ocr_image_with_ollama(
        image_bytes=img,
        model=model,
        prompt=prompt,
        base_url=base_url,
        timeout=timeout,
        stream=stream,
        think=think,
        token_callback=token_callback,
    )
    elapsed = time.perf_counter() - page_start
    return page_idx, strip_code_fences(text), elapsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OCR a PDF with a local Ollama multimodal model."
    )
    parser.add_argument("pdf", type=Path, help="Path to input PDF")
    parser.add_argument(
        "-m",
        "--model",
        default="qwen3.5:latest",
        help="Ollama model name (default: qwen3.5:latest)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("ocr_output.md"),
        help="Output markdown path (default: ocr_output.md)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="Page rendering DPI (default: 120)",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="OCR instruction prompt",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Request timeout in seconds (default: 180)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream OCR tokens/chunks to stderr while each page is processed",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable model reasoning mode (disabled by default for faster OCR)",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=1,
        help="1-based page index to start from (default: 1)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Maximum number of pages to OCR (0 means all pages)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of pages to OCR in parallel (default: 1)",
    )
    parser.add_argument(
        "--transactions-csv",
        type=Path,
        default=None,
        help="Output CSV path for extracted transactions (default: <output_stem>_transactions.csv)",
    )
    parser.add_argument(
        "--categorized-csv",
        type=Path,
        default=None,
        help="Output CSV path for categorized transactions (default: <output_stem>_categorized.csv)",
    )
    parser.add_argument(
        "--categorize",
        action="store_true",
        help="Run model-based transaction categorization after CSV extraction",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Comma-separated list or JSON array of categories for --categorize (default: built-in budgeting categories)",
    )
    parser.add_argument(
        "--rules-file",
        type=Path,
        default=DEFAULT_RULES_PATH,
        help="Path to category rules file used by --categorize (default: rules.md)",
    )
    parser.add_argument(
        "--skip-postprocess",
        action="store_true",
        help="Skip transaction CSV extraction and optional categorization after OCR",
    )
    parser.add_argument(
        "--postprocess-model",
        default=None,
        help="Model for --categorize pass (default: same as --model)",
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        print(f"Input PDF not found: {args.pdf}", file=sys.stderr)
        return 1

    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: PyMuPDF.\nInstall with: .venv/bin/python -m pip install PyMuPDF"
        ) from exc

    with fitz.open(args.pdf) as doc:
        page_count = doc.page_count
    if not page_count:
        print("PDF has no pages.", file=sys.stderr)
        return 1
    if args.start_page < 1 or args.start_page > page_count:
        print(f"--start-page must be between 1 and {page_count}.", file=sys.stderr)
        return 1
    if args.max_pages < 0:
        print("--max-pages must be >= 0.", file=sys.stderr)
        return 1
    if args.workers < 1:
        print("--workers must be >= 1.", file=sys.stderr)
        return 1
    start_idx = args.start_page - 1
    end_idx = page_count
    if args.max_pages:
        end_idx = min(page_count, start_idx + args.max_pages)
    total_pages = end_idx - start_idx
    page_indices = list(range(start_idx, end_idx))
    page_map = {}
    overall_start = time.perf_counter()
    done_count = 0
    stream_lock = threading.Lock()

    def make_token_printer(label: str) -> Callable[[str], None]:
        at_line_start = True

        def _print_token(token: str) -> None:
            nonlocal at_line_start
            with stream_lock:
                for piece in token.splitlines(keepends=True):
                    if at_line_start:
                        print(f"[{label} token] ", end="", file=sys.stderr)
                        at_line_start = False
                    print(piece, end="", file=sys.stderr, flush=True)
                    if piece.endswith("\n"):
                        at_line_start = True

        return _print_token

    if args.workers == 1:
        for local_i, page_idx in enumerate(page_indices, start=1):
            print(
                f"[{local_i}/{total_pages}] Starting page {page_idx + 1}...",
                file=sys.stderr,
            )
            _, text, page_elapsed = ocr_page_from_pdf(
                pdf_path=args.pdf,
                page_idx=page_idx,
                dpi=args.dpi,
                model=args.model,
                prompt=args.prompt,
                base_url=args.base_url,
                timeout=args.timeout,
                stream=args.stream,
                think=args.think,
                token_callback=make_token_printer(f"Page {page_idx + 1}")
                if args.stream
                else None,
            )
            if args.stream:
                with stream_lock:
                    print("", file=sys.stderr, flush=True)
            page_map[page_idx] = text
            done_count += 1
            overall_elapsed = time.perf_counter() - overall_start
            avg_per_page = overall_elapsed / done_count
            remaining = total_pages - done_count
            eta = avg_per_page * remaining
            print(
                f"[{done_count}/{total_pages}] Finished page {page_idx + 1} "
                f"in {format_duration(page_elapsed)} "
                f"(elapsed {format_duration(overall_elapsed)}, ETA {format_duration(eta)})",
                file=sys.stderr,
            )
    else:
        print(
            f"Running OCR with {args.workers} workers across {total_pages} pages...",
            file=sys.stderr,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {}
            for queued_i, page_idx in enumerate(page_indices, start=1):
                future = executor.submit(
                    ocr_page_from_pdf,
                    args.pdf,
                    page_idx,
                    args.dpi,
                    args.model,
                    args.prompt,
                    args.base_url,
                    args.timeout,
                    args.stream,
                    args.think,
                    make_token_printer(f"Page {page_idx + 1}") if args.stream else None,
                )
                futures[future] = page_idx
                print(
                    f"[{queued_i}/{total_pages}] Queued page {page_idx + 1}",
                    file=sys.stderr,
                )
            for future in as_completed(futures):
                page_idx = futures[future]
                try:
                    _, text, page_elapsed = future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"Failed on page {page_idx + 1}: {exc}", file=sys.stderr)
                    return 1
                if args.stream:
                    with stream_lock:
                        print("", file=sys.stderr, flush=True)
                page_map[page_idx] = text
                done_count += 1
                overall_elapsed = time.perf_counter() - overall_start
                avg_per_page = overall_elapsed / done_count
                remaining = total_pages - done_count
                eta = avg_per_page * remaining
                print(
                    f"[{done_count}/{total_pages}] Finished page {page_idx + 1} "
                    f"in {format_duration(page_elapsed)} "
                    f"(elapsed {format_duration(overall_elapsed)}, ETA {format_duration(eta)})",
                    file=sys.stderr,
                )

    page_text = [page_map[i] for i in page_indices]
    output_text = build_output(page_text, start_page=args.start_page)
    args.output.write_text(output_text, encoding="utf-8")
    total_elapsed = time.perf_counter() - overall_start
    avg_elapsed = total_elapsed / total_pages
    print(
        f"OCR complete: {total_pages} pages in {format_duration(total_elapsed)} "
        f"(avg {format_duration(avg_elapsed)}/page)",
        file=sys.stderr,
    )
    print(f"Wrote OCR markdown to: {args.output}", file=sys.stderr)

    if args.skip_postprocess:
        return 0

    transactions_csv_path = (
        args.transactions_csv
        if args.transactions_csv is not None
        else args.output.with_name(f"{args.output.stem}_transactions.csv")
    )
    categorized_csv_path = (
        args.categorized_csv
        if args.categorized_csv is not None
        else args.output.with_name(f"{args.output.stem}_categorized.csv")
    )

    print("Starting transaction extraction pass...", file=sys.stderr)
    extract_start = time.perf_counter()
    ocr_from_file = args.output.read_text(encoding="utf-8", errors="replace")
    print(f"Loaded OCR text from: {args.output}", file=sys.stderr)
    transactions = extract_transactions_from_ocr(ocr_from_file)
    if not transactions:
        print(
            "No transaction rows found in OCR output. Keeping OCR markdown only.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Prepared {len(transactions)} transaction rows from OCR output.",
        file=sys.stderr,
    )
    transactions_csv_path.write_text(
        build_transactions_csv(transactions),
        encoding="utf-8",
    )
    print(
        f"Wrote transactions CSV to: {transactions_csv_path} "
        f"({len(transactions)} rows, {format_duration(time.perf_counter() - extract_start)})",
        file=sys.stderr,
    )

    if not args.categorize:
        return 0

    rules = load_category_rules(args.rules_file)
    categories = merge_rule_categories(resolve_categories(args.categories), rules)
    validate_category_rules(rules, categories)
    categorize_model = args.postprocess_model or args.model
    print(
        f"Starting transaction categorization pass with {len(categories)} categories "
        f"and {len(rules)} rules...",
        file=sys.stderr,
    )
    categorize_start = time.perf_counter()
    categorized_rows = categorize_transactions(
        transactions=transactions,
        categories=categories,
        rules=rules,
        model=categorize_model,
        base_url=args.base_url,
        timeout=args.timeout,
        stream=args.stream,
        think=args.think,
        token_printer_factory=make_token_printer,
    )
    categorized_rows = sort_categorized_rows(categorized_rows, categories)
    categorized_csv_path.write_text(
        build_csv(categorized_rows, CATEGORIZED_TRANSACTION_FIELDS),
        encoding="utf-8",
    )
    if args.stream:
        with stream_lock:
            print("", file=sys.stderr, flush=True)
    print(
        f"Wrote categorized CSV to: {categorized_csv_path} "
        f"({len(categorized_rows)} rows, {format_duration(time.perf_counter() - categorize_start)})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
