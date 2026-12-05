"""Unit tests for the Botivate Stock Helper LangChain tools and CSV database access."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool

import agent.tools as tools_module
from agent.tools import check_availability, get_product, list_low_stock


def _write_csv(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_a_get_product_by_sku() -> None:
    """TEST A: get_product('BRG-6205') returns exact mandatory product details."""
    result = get_product.invoke({"sku_or_name": "BRG-6205"})
    assert result["status"] == "ok"
    assert result["found"] is True
    assert result["sku"] == "BRG-6205"
    assert result["name"] == "Ball Bearing 6205"
    assert result["price_inr"] == 85
    assert result["stock_qty"] == 12
    assert result["reorder_level"] == 50
    assert result["low_stock"] is True


def test_b_get_product_by_name() -> None:
    """TEST B: get_product('Ball Bearing 6205') returns the same product details."""
    by_sku = get_product.invoke({"sku_or_name": "BRG-6205"})
    by_name = get_product.invoke({"sku_or_name": "Ball Bearing 6205"})
    assert by_name == by_sku


def test_c_get_product_unknown() -> None:
    """TEST C: get_product('XYZ-999') returns a clean not-found response."""
    result = get_product.invoke({"sku_or_name": "XYZ-999"})
    assert result["status"] == "not_found"
    assert result["found"] is False
    assert "not found" in result["error"].lower()


def test_d_list_low_stock() -> None:
    """TEST D: list_low_stock() includes BRG-6205 and reports all 7 low-stock items."""
    result = list_low_stock.invoke({})
    assert result["status"] == "ok"
    assert result["low_stock_count"] == 7
    assert len(result["products"]) == 7

    skus = [item["sku"] for item in result["products"]]
    assert "BRG-6205" in skus
    for item in result["products"]:
        assert item["stock_qty"] < item["reorder_level"]


def test_d_list_low_stock_empty_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """list_low_stock() handles CSV databases with zero low-stock products cleanly."""
    csv_path = _write_csv(
        tmp_path / "healthy.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "BRG-1000,Healthy Bearing,100,50,10\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", csv_path)

    result = list_low_stock.invoke({})
    assert result["status"] == "ok"
    assert result["low_stock_count"] == 0
    assert result["products"] == []
    assert "no products" in result["message"].lower()


def test_e_check_availability_sufficient_stock() -> None:
    """TEST E: check_availability('V-Belt A42', 20) reports 38 available and True."""
    result = check_availability.invoke({"name": "V-Belt A42", "qty": 20})
    assert result["status"] == "ok"
    assert result["found"] is True
    assert result["sku"] == "VBL-A42"
    assert result["name"] == "V-Belt A42"
    assert result["requested_qty"] == 20
    assert result["available_stock"] == 38
    assert result["available"] is True

    by_sku = check_availability.invoke({"name": "VBL-A42", "qty": 20})
    assert by_sku == result


def test_f_check_availability_insufficient_stock() -> None:
    """TEST F: check_availability('V-Belt A42', 50) reports 38 available and False."""
    result = check_availability.invoke({"name": "V-Belt A42", "qty": 50})
    assert result["status"] == "ok"
    assert result["found"] is True
    assert result["available_stock"] == 38
    assert result["requested_qty"] == 50
    assert result["available"] is False


def test_g_check_availability_zero_quantity() -> None:
    """TEST G: check_availability('V-Belt A42', 0) returns a validation error."""
    result = check_availability.invoke({"name": "V-Belt A42", "qty": 0})
    assert result["status"] == "error"
    assert result["available"] is False
    assert "validation error" in result["error"].lower()


def test_h_check_availability_negative_quantity() -> None:
    """TEST H: check_availability('V-Belt A42', -5) returns a validation error."""
    result = check_availability.invoke({"name": "V-Belt A42", "qty": -5})
    assert result["status"] == "error"
    assert result["available"] is False
    assert "validation error" in result["error"].lower()


@pytest.mark.parametrize("bad_qty", ["abc", "20", 2.5, True, False, None])
def test_check_availability_invalid_quantity_types(bad_qty: object) -> None:
    """check_availability rejects non-integer quantity types without crashing."""
    invoke_res = check_availability.invoke({"name": "V-Belt A42", "qty": bad_qty})
    assert invoke_res["status"] == "error"
    assert invoke_res["available"] is False
    assert "validation error" in invoke_res["error"].lower()

    direct_res = check_availability.func("V-Belt A42", bad_qty)  # type: ignore[arg-type]
    assert direct_res["status"] == "error"
    assert direct_res["available"] is False
    assert "validation error" in direct_res["error"].lower()


def test_i_check_availability_unknown_product() -> None:
    """TEST I: check_availability('XYZ-999', 5) returns product not found."""
    result = check_availability.invoke({"name": "XYZ-999", "qty": 5})
    assert result["status"] == "not_found"
    assert result["found"] is False
    assert result["available"] is False
    assert "not found" in result["error"].lower()


def test_j_case_insensitive_search() -> None:
    """TEST J: SKU and name lookups are case-insensitive and trim surrounding whitespace."""
    sku_res = get_product.invoke({"sku_or_name": "  brg-6205  "})
    name_res = get_product.invoke({"sku_or_name": "ball bearing 6205"})
    avail_res = check_availability.invoke({"name": "  v-BELT a42 ", "qty": 20})

    assert sku_res["sku"] == "BRG-6205"
    assert name_res["sku"] == "BRG-6205"
    assert avail_res["sku"] == "VBL-A42"
    assert avail_res["available"] is True


def test_k_empty_product_name_or_sku() -> None:
    """TEST K: Empty or whitespace-only product identifiers return validation errors."""
    for empty_val in ("", "   "):
        prod_res = get_product.invoke({"sku_or_name": empty_val})
        assert prod_res["status"] == "error"
        assert prod_res["found"] is False
        assert "validation error" in prod_res["error"].lower()

        avail_res = check_availability.invoke({"name": empty_val, "qty": 5})
        assert avail_res["status"] == "error"
        assert avail_res["available"] is False
        assert "validation error" in avail_res["error"].lower()


def test_l_missing_and_malformed_csv_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST L: Tools handle missing files, missing columns, ragged rows, and bad numbers safely."""
    missing_path = tmp_path / "does_not_exist.csv"
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", missing_path)
    assert get_product.invoke({"sku_or_name": "BRG-6205"})["status"] == "error"
    assert list_low_stock.invoke({})["status"] == "error"
    assert check_availability.invoke({"name": "BRG-6205", "qty": 1})["status"] == "error"

    empty_csv = _write_csv(tmp_path / "empty.csv", "")
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", empty_csv)
    assert "empty" in get_product.invoke({"sku_or_name": "BRG-6205"})["error"].lower()

    bad_cols_csv = _write_csv(
        tmp_path / "bad_cols.csv",
        "sku,name,price_inr\nBRG-6205,Ball Bearing 6205,85\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", bad_cols_csv)
    assert "missing required csv columns" in list_low_stock.invoke({})["error"].lower()

    ragged_csv = _write_csv(
        tmp_path / "ragged.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "BRG-6205,Ball Bearing 6205,85,12\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", ragged_csv)
    assert "malformed csv row" in check_availability.invoke({"name": "BRG-6205", "qty": 1})["error"].lower()

    bad_numeric_csv = _write_csv(
        tmp_path / "bad_num.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "BRG-6205,Ball Bearing 6205,-10,12,50\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", bad_numeric_csv)
    assert "price_inr must be > 0" in get_product.invoke({"sku_or_name": "BRG-6205"})["error"].lower()

    bad_stock_csv = _write_csv(
        tmp_path / "bad_stock.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "BRG-6205,Ball Bearing 6205,85,12.5,50\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", bad_stock_csv)
    assert "invalid integer" in list_low_stock.invoke({})["error"].lower()


def test_ambiguous_product_match_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Duplicate matching identifiers fail cleanly instead of guessing."""
    ambiguous_csv = _write_csv(
        tmp_path / "ambiguous.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "SKU-1,Common Bolt,50,10,5\n"
        "SKU-2,Common Bolt,60,20,5\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", ambiguous_csv)

    res = get_product.invoke({"sku_or_name": "Common Bolt"})
    assert res["status"] == "error"
    assert res["found"] is False
    assert "ambiguous" in res["error"].lower()


def test_path_independent_of_cwd_and_no_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Database path resolves relative to project root and reloads live CSV updates."""
    monkeypatch.chdir(tmp_path)
    real_res = get_product.invoke({"sku_or_name": "BRG-6205"})
    assert real_res["status"] == "ok"
    assert real_res["stock_qty"] == 12

    live_csv = _write_csv(
        tmp_path / "live.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "TST-1,Test Item,100,10,20\n",
    )
    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", live_csv)
    assert get_product.invoke({"sku_or_name": "TST-1"})["stock_qty"] == 10

    _write_csv(
        live_csv,
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "TST-1,Test Item,100,35,20\n",
    )
    updated = get_product.invoke({"sku_or_name": "TST-1"})
    assert updated["stock_qty"] == 35
    assert updated["low_stock"] is False


def test_check_availability_does_not_modify_csv() -> None:
    """Availability checks must be strictly read-only on data/products.csv."""
    before = tools_module.PRODUCTS_CSV_PATH.read_text(encoding="utf-8")
    check_availability.invoke({"name": "V-Belt A42", "qty": 20})
    after = tools_module.PRODUCTS_CSV_PATH.read_text(encoding="utf-8")
    assert after == before


def test_langchain_tool_interface_and_schemas() -> None:
    """TASK 6: Verify real LangChain tool instances, metadata, schemas, and ToolCall execution."""
    tools = [get_product, list_low_stock, check_availability]
    expected_names = ["get_product", "list_low_stock", "check_availability"]
    assert [t.name for t in tools] == expected_names

    for tool_obj in tools:
        assert isinstance(tool_obj, BaseTool)
        assert isinstance(tool_obj.description, str) and len(tool_obj.description.strip()) > 10
        assert tool_obj.args_schema is not None
        schema = tool_obj.get_input_schema().model_json_schema()
        assert schema["type"] == "object"

    gp_schema = get_product.get_input_schema().model_json_schema()
    assert list(gp_schema["properties"].keys()) == ["sku_or_name"]
    assert gp_schema["properties"]["sku_or_name"]["type"] == "string"
    assert gp_schema["required"] == ["sku_or_name"]

    lls_schema = list_low_stock.get_input_schema().model_json_schema()
    assert lls_schema["properties"] == {}

    ca_schema = check_availability.get_input_schema().model_json_schema()
    assert set(ca_schema["properties"].keys()) == {"name", "qty"}
    assert ca_schema["properties"]["name"]["type"] == "string"
    assert ca_schema["properties"]["qty"]["type"] == "integer"
    assert set(ca_schema["required"]) == {"name", "qty"}

    # JSON-serializability and LangChain ToolCall invocation compatibility
    for output in (
        get_product.invoke({"sku_or_name": "BRG-6205"}),
        list_low_stock.invoke({}),
        check_availability.invoke({"name": "V-Belt A42", "qty": 20}),
        check_availability.invoke({"name": "V-Belt A42", "qty": "invalid"}),
    ):
        json.dumps(output)

    tool_msg = check_availability.invoke(
        {
            "name": "check_availability",
            "args": {"name": "V-Belt A42", "qty": 20},
            "id": "call_test_1",
            "type": "tool_call",
        }
    )
    assert isinstance(tool_msg, ToolMessage)
    payload = json.loads(tool_msg.content)
    assert payload["sku"] == "VBL-A42"
    assert payload["available"] is True


@pytest.mark.parametrize(
    "bad_price",
    ["1_00", "1e2", "1.5e2", "nan", "inf", "-10", "0", "", "abc"],
)
def test_strict_numeric_price_consistency_between_loader_and_validator(
    bad_price: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both load_products() and validate_products_csv() reject malformed price formats."""
    from data.validate_data import validate_products_csv

    csv_path = _write_csv(
        tmp_path / "bad_price.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        f"BRG-6205,Ball Bearing 6205,{bad_price},12,50\n",
    )

    with pytest.raises(tools_module.ProductDatabaseError):
        tools_module.load_products(csv_path)

    ok = validate_products_csv(csv_path)
    out = capsys.readouterr().out
    assert ok is False
    if bad_price == "":
        assert "[FAIL] No Missing Values:" in out
    else:
        assert "[FAIL] Valid Positive Prices:" in out


@pytest.mark.parametrize("bad_int", ["1_00", "1e2", "12.5", "-1", "", "abc"])
def test_strict_numeric_stock_consistency_between_loader_and_validator(
    bad_int: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both load_products() and validate_products_csv() reject malformed integer stock formats."""
    from data.validate_data import validate_products_csv

    csv_path = _write_csv(
        tmp_path / "bad_stock_fmt.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        f"BRG-6205,Ball Bearing 6205,85,{bad_int},50\n",
    )

    with pytest.raises(tools_module.ProductDatabaseError):
        tools_module.load_products(csv_path)

    ok = validate_products_csv(csv_path)
    out = capsys.readouterr().out
    assert ok is False
    if bad_int == "":
        assert "[FAIL] No Missing Values:" in out
    else:
        assert "[FAIL] Non-Negative Integer Stock:" in out


def test_valid_decimal_and_zero_stock_accepted(tmp_path: Path) -> None:
    """Valid decimal prices and zero stock remain accepted by loader and validator."""
    csv_path = _write_csv(
        tmp_path / "valid_nums.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        "BRG-6205,Ball Bearing 6205,85.50,0,50\n"
        "IND-SEAL,Oil Seal,.75,10,5\n",
    )
    products = tools_module.load_products(csv_path)
    assert len(products) == 2
    assert products[0].price_inr == 85.5
    assert products[0].stock_qty == 0
    assert products[1].price_inr == 0.75


@pytest.mark.parametrize(
    ("sku1", "name1", "sku2", "name2", "expected_field"),
    [
        ("BRG-6205", "Ball Bearing 6205", "brg-6205", "Ball Bearing 6204", "SKU"),
        ("BRG-6205", "Ball Bearing 6205", "  BRG-6205 ", "Ball Bearing 6204", "SKU"),
        ("BRG-6205", "Ball Bearing 6205", "BRG-6204", "ball bearing 6205", "product name"),
        ("BRG-6205", "Ball Bearing 6205", "BRG-6204", "  Ball   Bearing   6205 ", "product name"),
    ],
)
def test_duplicate_sku_and_name_rejected_consistently(
    sku1: str,
    name1: str,
    sku2: str,
    name2: str,
    expected_field: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Duplicate SKUs and whitespace/case-normalized names fail in both loader and validator."""
    from data.validate_data import validate_products_csv

    dup_csv = _write_csv(
        tmp_path / "duplicates.csv",
        "sku,name,price_inr,stock_qty,reorder_level\n"
        f"{sku1},{name1},85,12,50\n"
        f"{sku2},{name2},72,64,40\n",
    )

    with pytest.raises(tools_module.ProductDatabaseError) as exc_info:
        tools_module.load_products(dup_csv)
    assert f"Duplicate {expected_field}" in str(exc_info.value)

    monkeypatch.setattr(tools_module, "PRODUCTS_CSV_PATH", dup_csv)
    low_res = list_low_stock.invoke({})
    assert low_res["status"] == "error"
    assert f"Duplicate {expected_field}" in low_res["error"]

    ok = validate_products_csv(dup_csv)
    out = capsys.readouterr().out
    assert ok is False
    if expected_field == "SKU":
        assert "[FAIL] Unique SKUs:" in out
    else:
        assert "[FAIL] Unique Product Names:" in out


def test_real_20_product_csv_passes_strict_validation() -> None:
    """Existing 20-product data/products.csv remains completely valid under strict checks."""
    from data.validate_data import validate_products_csv

    products = tools_module.load_products()
    assert len(products) == 20
    assert validate_products_csv(tools_module.PRODUCTS_CSV_PATH) is True
