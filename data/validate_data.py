"""Validation script for the Botivate Stock Helper product database."""

from __future__ import annotations

import csv
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools import (  # noqa: E402
    REQUIRED_COLUMNS,
    ProductDatabaseError,
    normalize_name,
    normalize_sku,
    parse_int_column,
    parse_positive_price,
)

EXPECTED_COLUMNS = list(REQUIRED_COLUMNS)
EXPECTED_RECORD_COUNT = 20
MANDATORY_PRODUCT = {
    "sku": "BRG-6205",
    "name": "Ball Bearing 6205",
    "price_inr": 85.0,
    "stock_qty": 12,
    "reorder_level": 50,
}
MIN_VBELT_STOCK = 25
MIN_LOW_STOCK_COUNT = 2


@dataclass(frozen=True)
class ProductRecord:
    """Validated numeric and string fields for a single product row."""

    row_num: int
    sku: str
    name: str
    price_inr: float
    stock_qty: int
    reorder_level: int


def _report_check(name: str, passed: bool, detail: str, results: list[bool]) -> None:
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {detail}")
    results.append(passed)


def _find_normalized_duplicates(
    values: list[str],
    normalizer: Callable[[str], str],
) -> list[str]:
    seen: dict[str, str] = {}
    dups: list[str] = []
    for val in values:
        key = normalizer(val)
        if key in seen:
            dups.append(f"{val!r} (conflicts with {seen[key]!r})")
        else:
            seen[key] = val
    return dups


def validate_products_csv(csv_path: Path) -> bool:
    """Validate data/products.csv against all Phase 2 schema and business rules."""
    results: list[bool] = []

    if not csv_path.is_file():
        _report_check("CSV File Exists", False, f"Missing file: {csv_path}", results)
        return False
    _report_check("CSV File Exists", True, str(csv_path), results)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        all_rows = list(csv.reader(handle))

    if not all_rows:
        _report_check("Required Columns & Order", False, "CSV file is empty", results)
        return False

    header = all_rows[0]
    data_rows = all_rows[1:]

    columns_ok = header == EXPECTED_COLUMNS
    _report_check(
        "Required Columns & Order",
        columns_ok,
        f"found={header}, expected={EXPECTED_COLUMNS}",
        results,
    )

    ragged_rows = [
        idx for idx, row in enumerate(data_rows, start=2) if len(row) != len(EXPECTED_COLUMNS)
    ]
    _report_check(
        "Row Field Count",
        not ragged_rows,
        "All rows match header width" if not ragged_rows else f"Ragged lines: {ragged_rows}",
        results,
    )

    count_ok = len(data_rows) == EXPECTED_RECORD_COUNT
    _report_check(
        "Exact Product Count",
        count_ok,
        f"found={len(data_rows)}, expected={EXPECTED_RECORD_COUNT}",
        results,
    )

    missing_cells: list[str] = []
    skus: list[str] = []
    names: list[str] = []
    price_errors: list[str] = []
    stock_errors: list[str] = []
    reorder_errors: list[str] = []
    parsed_products: list[ProductRecord] = []

    for row_num, row in enumerate(data_rows, start=2):
        if len(row) != len(EXPECTED_COLUMNS):
            continue

        stripped = [cell.strip() for cell in row]
        for col_name, cell_val in zip(EXPECTED_COLUMNS, stripped):
            if not cell_val:
                missing_cells.append(f"line {row_num} ({col_name})")

        sku, name, raw_price, raw_stock, raw_reorder = stripped
        if sku:
            skus.append(sku)
        if name:
            names.append(name)

        price_val: float | None = None
        stock_val: int | None = None
        reorder_val: int | None = None

        try:
            price_val = float(parse_positive_price(raw_price, row_num))
        except ProductDatabaseError as exc:
            price_errors.append(f"{sku or name}: {exc}")

        try:
            stock_val = parse_int_column(raw_stock, "stock_qty", row_num, minimum=0)
        except ProductDatabaseError as exc:
            stock_errors.append(f"{sku or name}: {exc}")

        try:
            reorder_val = parse_int_column(raw_reorder, "reorder_level", row_num, minimum=1)
        except ProductDatabaseError as exc:
            reorder_errors.append(f"{sku or name}: {exc}")

        if (
            sku
            and name
            and price_val is not None
            and stock_val is not None
            and reorder_val is not None
        ):
            parsed_products.append(
                ProductRecord(
                    row_num=row_num,
                    sku=sku,
                    name=name,
                    price_inr=price_val,
                    stock_qty=stock_val,
                    reorder_level=reorder_val,
                )
            )

    _report_check(
        "No Missing Values",
        not missing_cells,
        "0 missing values" if not missing_cells else f"Missing at: {missing_cells}",
        results,
    )

    dup_skus = _find_normalized_duplicates(skus, normalize_sku)
    _report_check(
        "Unique SKUs",
        not dup_skus and len(skus) == len(data_rows),
        f"{len(skus)} unique SKUs" if not dup_skus else f"Duplicates: {dup_skus}",
        results,
    )

    dup_names = _find_normalized_duplicates(names, normalize_name)
    _report_check(
        "Unique Product Names",
        not dup_names and len(names) == len(data_rows),
        f"{len(names)} unique names" if not dup_names else f"Duplicates: {dup_names}",
        results,
    )

    _report_check(
        "Valid Positive Prices",
        not price_errors,
        "All prices > 0" if not price_errors else f"Invalid prices: {price_errors}",
        results,
    )

    _report_check(
        "Non-Negative Integer Stock",
        not stock_errors,
        "All stock_qty >= 0 (int)" if not stock_errors else f"Invalid stock: {stock_errors}",
        results,
    )

    _report_check(
        "Positive Integer Reorder Levels",
        not reorder_errors,
        "All reorder_level > 0 (int)"
        if not reorder_errors
        else f"Invalid reorder levels: {reorder_errors}",
        results,
    )

    brg_matches = [p for p in parsed_products if p.sku == MANDATORY_PRODUCT["sku"]]
    if len(brg_matches) != 1:
        _report_check(
            "Mandatory BRG-6205 Values",
            False,
            f"Expected 1 BRG-6205 record, found {len(brg_matches)}",
            results,
        )
    else:
        brg = brg_matches[0]
        brg_exact = (
            brg.name == MANDATORY_PRODUCT["name"]
            and math.isclose(brg.price_inr, MANDATORY_PRODUCT["price_inr"], rel_tol=0.0, abs_tol=1e-9)
            and brg.stock_qty == MANDATORY_PRODUCT["stock_qty"]
            and brg.reorder_level == MANDATORY_PRODUCT["reorder_level"]
            and brg.stock_qty < brg.reorder_level
        )
        _report_check(
            "Mandatory BRG-6205 Values",
            brg_exact,
            (
                f"sku={brg.sku}, name={brg.name!r}, price_inr={brg.price_inr:g}, "
                f"stock_qty={brg.stock_qty}, reorder_level={brg.reorder_level}"
            ),
            results,
        )

    vbelt_matches = [
        p for p in parsed_products if "v-belt" in p.name.lower() or "vbelt" in p.name.lower()
    ]
    vbelt_ready = [p for p in vbelt_matches if p.stock_qty >= MIN_VBELT_STOCK]
    _report_check(
        "V-Belt Availability (>= 25)",
        bool(vbelt_ready),
        (
            ", ".join(f"{p.sku} ({p.name}: stock_qty={p.stock_qty})" for p in vbelt_ready)
            if vbelt_ready
            else "No V-belt product with stock_qty >= 25 found"
        ),
        results,
    )

    low_stock_items = [p for p in parsed_products if p.stock_qty < p.reorder_level]
    _report_check(
        "Multiple Low-Stock Products",
        len(low_stock_items) >= MIN_LOW_STOCK_COUNT,
        f"count={len(low_stock_items)} ({', '.join(p.sku for p in low_stock_items)})",
        results,
    )

    passed_count = sum(1 for ok in results if ok)
    total_checks = len(results)
    all_passed = all(results)
    print(f"\nSUMMARY: {'PASS' if all_passed else 'FAIL'} ({passed_count}/{total_checks} checks passed)")
    return all_passed


def main() -> int:
    """Entry point for CLI execution."""
    csv_path = Path(__file__).resolve().parent / "products.csv"
    return 0 if validate_products_csv(csv_path) else 1


if __name__ == "__main__":
    sys.exit(main())
