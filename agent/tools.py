"""CSV database access and LangChain tools for Botivate Stock Helper."""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.tools import tool
from pydantic import BaseModel, Field, StrictInt, StrictStr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRODUCTS_CSV_PATH = PROJECT_ROOT / "data" / "products.csv"
REQUIRED_COLUMNS = ("sku", "name", "price_inr", "stock_qty", "reorder_level")

_INT_PATTERN = re.compile(r"^[+-]?\d+$", re.ASCII)
_FLOAT_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$", re.ASCII)


class ProductDatabaseError(ValueError):
    """Raised when the product CSV database is missing, unreadable, or malformed."""


class ProductLookupError(LookupError):
    """Raised when a product query fails due to missing or ambiguous matches."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Product:
    """Normalized inventory record loaded from the CSV product database."""

    sku: str
    name: str
    price_inr: int | float
    stock_qty: int
    reorder_level: int

    @property
    def low_stock(self) -> bool:
        """Return True when current stock is strictly below reorder level."""
        return self.stock_qty < self.reorder_level


def normalize_sku(raw: str) -> str:
    """Normalize a SKU for case-insensitive, whitespace-trimmed comparison."""
    return raw.strip().casefold()


def normalize_name(raw: str) -> str:
    """Normalize a product name using case-folding and collapsed whitespace."""
    return " ".join(raw.split()).casefold()


def parse_positive_price(raw: str, row_num: int) -> int | float:
    """Parse a finite strictly positive price without underscores or scientific notation."""
    text = raw.strip()
    if not _FLOAT_PATTERN.fullmatch(text):
        raise ProductDatabaseError(f"Invalid price_inr at line {row_num}: {raw!r}")
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ProductDatabaseError(f"price_inr must be > 0 at line {row_num}: {raw!r}")
    return int(value) if value.is_integer() else value


def parse_int_column(raw: str, column: str, row_num: int, *, minimum: int) -> int:
    """Parse a strict ASCII integer column and enforce its inclusive minimum."""
    text = raw.strip()
    if not _INT_PATTERN.fullmatch(text):
        raise ProductDatabaseError(f"Invalid integer for {column} at line {row_num}: {raw!r}")
    value = int(text)
    if value < minimum:
        raise ProductDatabaseError(
            f"{column} must be >= {minimum} at line {row_num}: got {value}"
        )
    return value


def load_products(csv_path: Path | None = None) -> list[Product]:
    """Load and validate all products directly from the CSV database on each call."""
    target_path = PRODUCTS_CSV_PATH if csv_path is None else csv_path
    if not target_path.is_file():
        raise ProductDatabaseError(f"Product database file not found: {target_path}")

    try:
        with target_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ProductDatabaseError(f"Failed to read product CSV: {exc}") from exc

    if not rows:
        raise ProductDatabaseError("Product database CSV is empty (missing header row).")

    header = [col.strip() for col in rows[0]]
    if len(set(header)) != len(header):
        raise ProductDatabaseError(f"Duplicate column names in CSV header: {header}")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in header]
    if missing_cols:
        raise ProductDatabaseError(
            f"Missing required CSV columns: {missing_cols}. Found: {header}"
        )

    col_idx = {col: header.index(col) for col in REQUIRED_COLUMNS}
    products: list[Product] = []
    seen_skus: dict[str, tuple[int, str]] = {}
    seen_names: dict[str, tuple[int, str]] = {}

    for row_num, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ProductDatabaseError(
                f"Malformed CSV row at line {row_num}: expected {len(header)} fields, got {len(row)}"
            )

        sku = row[col_idx["sku"]].strip()
        name = row[col_idx["name"]].strip()
        if not sku or not name:
            raise ProductDatabaseError(
                f"Missing required product identifier at line {row_num}: sku={sku!r}, name={name!r}"
            )

        sku_key = normalize_sku(sku)
        if sku_key in seen_skus:
            prev_row, prev_sku = seen_skus[sku_key]
            raise ProductDatabaseError(
                f"Duplicate SKU (ambiguous identifier) at line {row_num}: {sku!r} matches line {prev_row} ({prev_sku!r})."
            )
        seen_skus[sku_key] = (row_num, sku)

        name_key = normalize_name(name)
        if name_key in seen_names:
            prev_row, prev_name = seen_names[name_key]
            raise ProductDatabaseError(
                f"Duplicate product name (ambiguous identifier) at line {row_num}: {name!r} matches line {prev_row} ({prev_name!r})."
            )
        seen_names[name_key] = (row_num, name)

        price_inr = parse_positive_price(row[col_idx["price_inr"]], row_num)
        stock_qty = parse_int_column(row[col_idx["stock_qty"]], "stock_qty", row_num, minimum=0)
        reorder_level = parse_int_column(
            row[col_idx["reorder_level"]], "reorder_level", row_num, minimum=1
        )

        products.append(
            Product(
                sku=sku,
                name=name,
                price_inr=price_inr,
                stock_qty=stock_qty,
                reorder_level=reorder_level,
            )
        )

    return products


def _lookup_product(raw_query: str, products: list[Product]) -> Product:
    """Resolve an exact, case-insensitive SKU or whitespace-normalized product name match."""
    query = raw_query.strip()
    if not query:
        raise ProductLookupError("error", "Validation error: product SKU or name cannot be empty.")

    sku_query = normalize_sku(query)
    name_query = normalize_name(query)
    matched_indices: list[int] = []
    for idx, product in enumerate(products):
        if normalize_sku(product.sku) == sku_query or normalize_name(product.name) == name_query:
            matched_indices.append(idx)

    if len(matched_indices) > 1:
        raise ProductLookupError(
            "error",
            f"Ambiguous product query '{query}': matched {len(matched_indices)} records.",
        )
    if not matched_indices:
        raise ProductLookupError("not_found", f"Product '{query}' not found.")

    return products[matched_indices[0]]


class GetProductInput(BaseModel):
    """Input schema for retrieving a single product by SKU or exact name."""

    sku_or_name: StrictStr = Field(
        ...,
        description="Exact product SKU (e.g. 'BRG-6205') or product name (e.g. 'Ball Bearing 6205').",
    )


class ListLowStockInput(BaseModel):
    """Input schema for listing all low-stock products (takes no arguments)."""


class CheckAvailabilityInput(BaseModel):
    """Input schema for checking whether requested stock quantity is available."""

    name: StrictStr = Field(
        ...,
        description="Exact product SKU or product name to check stock for.",
    )
    qty: StrictInt = Field(
        ...,
        description="Requested positive integer quantity.",
    )


def _format_validation_error(exc: Exception) -> str:
    return f"Validation error: {exc}"


@tool(args_schema=GetProductInput)
def get_product(sku_or_name: str) -> dict[str, Any]:
    """Look up a single hardware product by exact SKU or product name (case-insensitive)."""
    if not isinstance(sku_or_name, str) or not sku_or_name.strip():
        return {
            "status": "error",
            "found": False,
            "error": "Validation error: sku_or_name must be a non-empty string.",
        }

    try:
        products = load_products()
        product = _lookup_product(sku_or_name, products)
    except ProductLookupError as exc:
        return {
            "status": exc.status,
            "found": False,
            "query": sku_or_name.strip(),
            "error": exc.message,
        }
    except ProductDatabaseError as exc:
        return {
            "status": "error",
            "found": False,
            "error": str(exc),
        }

    return {
        "status": "ok",
        "found": True,
        "sku": product.sku,
        "name": product.name,
        "price_inr": product.price_inr,
        "stock_qty": product.stock_qty,
        "reorder_level": product.reorder_level,
        "low_stock": product.low_stock,
    }


get_product.handle_validation_error = lambda exc: {
    "status": "error",
    "found": False,
    "error": _format_validation_error(exc),
}


@tool(args_schema=ListLowStockInput)
def list_low_stock() -> dict[str, Any]:
    """List every product whose current stock quantity is strictly below its reorder level."""
    try:
        products = load_products()
    except ProductDatabaseError as exc:
        return {
            "status": "error",
            "low_stock_count": 0,
            "products": [],
            "error": str(exc),
        }

    low_stock_items = [
        {
            "sku": p.sku,
            "name": p.name,
            "stock_qty": p.stock_qty,
            "reorder_level": p.reorder_level,
        }
        for p in products
        if p.low_stock
    ]

    result: dict[str, Any] = {
        "status": "ok",
        "low_stock_count": len(low_stock_items),
        "products": low_stock_items,
    }
    if not low_stock_items:
        result["message"] = "No products are currently below their reorder level."
    return result


list_low_stock.handle_validation_error = lambda exc: {
    "status": "error",
    "low_stock_count": 0,
    "products": [],
    "error": _format_validation_error(exc),
}


@tool(args_schema=CheckAvailabilityInput)
def check_availability(name: str, qty: int) -> dict[str, Any]:
    """Check whether a requested positive quantity of a product is available in stock."""
    if not isinstance(name, str) or not name.strip():
        return {
            "status": "error",
            "found": False,
            "available": False,
            "error": "Validation error: product name or SKU must be a non-empty string.",
        }

    if isinstance(qty, bool) or not isinstance(qty, int):
        return {
            "status": "error",
            "found": False,
            "available": False,
            "error": f"Validation error: requested quantity must be an integer (got {type(qty).__name__}).",
        }

    if qty <= 0:
        return {
            "status": "error",
            "found": False,
            "available": False,
            "requested_qty": qty,
            "error": f"Validation error: requested quantity must be a positive integer (got {qty}).",
        }

    try:
        products = load_products()
        product = _lookup_product(name, products)
    except ProductLookupError as exc:
        return {
            "status": exc.status,
            "found": False,
            "available": False,
            "query": name.strip(),
            "requested_qty": qty,
            "error": exc.message,
        }
    except ProductDatabaseError as exc:
        return {
            "status": "error",
            "found": False,
            "available": False,
            "error": str(exc),
        }

    return {
        "status": "ok",
        "found": True,
        "sku": product.sku,
        "name": product.name,
        "requested_qty": qty,
        "available_stock": product.stock_qty,
        "available": product.stock_qty >= qty,
    }


check_availability.handle_validation_error = lambda exc: {
    "status": "error",
    "found": False,
    "available": False,
    "error": _format_validation_error(exc),
}
