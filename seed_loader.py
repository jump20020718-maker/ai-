from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "ai_cs.db"
DEFAULT_PACKAGE_PATH = Path(r"C:\Users\JUMP\Downloads\ai_cs_rag_v2_package.zip")


DEFAULT_POLICY_RULES = [
    {
        "scene_code": "compatibility",
        "title": "电压 / 频率 / 插头兼容",
        "required_slots": ["sku_id", "country_of_use", "household_voltage_frequency", "plug_type"],
        "required_doc_types": ["compatibility_install_card", "sku_fact_card"],
        "boundary": "未命中兼容卡或缺少关键槽位时，不得直接承诺可以使用。",
        "manual_review_triggers": [
            "安全字段冲突",
            "兼容卡 verdict = manual_review",
            "用户坚持仅靠转接头解决",
        ],
    },
    {
        "scene_code": "installation",
        "title": "安装条件",
        "required_slots": ["sku_id", "installation_space", "water_drain_available", "ventilation_clearance"],
        "required_doc_types": ["compatibility_install_card"],
        "boundary": "没有安装条件卡或现场条件不明时，只能补槽或建议人工复核。",
        "manual_review_triggers": ["嵌入式设备", "大件设备", "改电改水", "现场条件不完整"],
    },
    {
        "scene_code": "warranty",
        "title": "保修地域",
        "required_slots": ["sku_id", "purchase_region", "usage_region", "invoice", "serial_number"],
        "required_doc_types": ["warranty_region_policy"],
        "boundary": "无品牌保修政策文档时，不得承诺全球联保或跨区保修。",
        "manual_review_triggers": ["跨区使用", "发票缺失", "序列号缺失", "政策表未覆盖"],
    },
    {
        "scene_code": "damage",
        "title": "签收破损",
        "required_slots": ["order_id", "signoff_time", "damage_photos", "unboxing_video"],
        "required_doc_types": ["damage_signoff_sop"],
        "boundary": "先取证再判责；证据不足时不承诺退款、换货或补偿。",
        "manual_review_triggers": ["高货值", "玻璃面板", "嵌入式设备", "超过报备时限"],
    },
    {
        "scene_code": "price",
        "title": "降价争议",
        "required_slots": ["order_id", "order_time", "price_gap", "campaign_type"],
        "required_doc_types": ["price_dispute_policy"],
        "boundary": "无政策卡不得承诺补差；AI 只能说明默认规则或发起例外审批。",
        "manual_review_triggers": ["例外审批", "高复购会员", "活动切换", "用户强烈投诉"],
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS source_assets (
            asset_name TEXT PRIMARY KEY,
            asset_type TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            summary_json TEXT NOT NULL,
            imported_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS workbook_sheets (
            workbook_name TEXT NOT NULL,
            sheet_name TEXT NOT NULL,
            max_row INTEGER NOT NULL,
            max_column INTEGER NOT NULL,
            headers_json TEXT NOT NULL,
            PRIMARY KEY (workbook_name, sheet_name)
        );

        CREATE TABLE IF NOT EXISTS products (
            sku_id TEXT PRIMARY KEY,
            brand_id TEXT,
            brand TEXT,
            category_id TEXT,
            category TEXT,
            model TEXT,
            product_name TEXT,
            subcategory TEXT,
            origin_country TEXT,
            target_region TEXT,
            rated_voltage TEXT,
            rated_frequency TEXT,
            plug_type TEXT,
            power_watt TEXT,
            certification_mark TEXT,
            dimensions TEXT,
            install_requirements TEXT,
            risk_level TEXT,
            warranty_mode TEXT,
            warranty_note TEXT,
            support_topics TEXT,
            high_risk_topics TEXT,
            must_use_rag TEXT,
            raw_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS knowledge_docs (
            doc_id TEXT PRIMARY KEY,
            doc_type TEXT NOT NULL,
            domain TEXT,
            title TEXT NOT NULL,
            priority_topic TEXT,
            source_type TEXT,
            replace_with_real_doc TEXT,
            risk_level TEXT,
            sku_id TEXT,
            brand TEXT,
            category TEXT,
            model TEXT,
            country_scope_json TEXT NOT NULL,
            raw_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS doc_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            topic TEXT,
            doc_type TEXT NOT NULL,
            risk_level TEXT,
            sku_id TEXT,
            searchable_text TEXT NOT NULL,
            chunk_text TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS eval_cases (
            case_id TEXT PRIMARY KEY,
            priority_topic TEXT,
            query TEXT NOT NULL,
            sku_id TEXT,
            expected_action TEXT,
            required_slots TEXT,
            required_docs TEXT,
            tool_required TEXT,
            must_refuse_without_rag TEXT,
            gold_rule TEXT,
            risk_level TEXT,
            raw_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS field_specs (
            field_id TEXT PRIMARY KEY,
            priority_topic TEXT,
            field_group TEXT,
            field_name TEXT NOT NULL,
            data_type TEXT,
            required_scope TEXT,
            definition TEXT,
            rule_text TEXT,
            example TEXT,
            source_of_truth TEXT,
            validation TEXT,
            conflict_rule TEXT,
            source_doc TEXT,
            answer_boundary TEXT,
            resolution_rule TEXT,
            raw_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS real_doc_checklist (
            check_id TEXT PRIMARY KEY,
            priority_topic TEXT,
            doc_name TEXT,
            doc_type TEXT,
            granularity TEXT,
            sku_id TEXT,
            brand TEXT,
            category TEXT,
            region TEXT,
            real_source TEXT,
            owner TEXT,
            file_format TEXT,
            key_fields TEXT,
            risk_level TEXT,
            status TEXT,
            refresh_frequency TEXT,
            launch_boundary TEXT,
            source_type TEXT,
            raw_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS policy_rules (
            scene_code TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            required_slots_json TEXT NOT NULL,
            required_doc_types_json TEXT NOT NULL,
            boundary TEXT NOT NULL,
            manual_review_triggers_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS metadata_index (
            index_key TEXT PRIMARY KEY,
            index_value TEXT NOT NULL,
            summary_json TEXT NOT NULL
        );
        """
    )
    conn.commit()


def _clear_seed_tables(conn: sqlite3.Connection) -> None:
    for table_name in [
        "source_assets",
        "workbook_sheets",
        "products",
        "knowledge_docs",
        "doc_chunks",
        "eval_cases",
        "field_specs",
        "real_doc_checklist",
        "policy_rules",
        "metadata_index",
    ]:
        conn.execute(f"DELETE FROM {table_name}")
    conn.commit()


def _read_csv_from_zip(zf: zipfile.ZipFile, file_name: str) -> list[dict[str, str]]:
    text = zf.read(file_name).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _read_jsonl_from_zip(zf: zipfile.ZipFile, file_name: str) -> list[dict[str, Any]]:
    text = zf.read(file_name).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _read_json_from_zip(zf: zipfile.ZipFile, file_name: str) -> list[dict[str, Any]]:
    return json.loads(zf.read(file_name).decode("utf-8"))


def _read_workbook_summary(zf: zipfile.ZipFile, file_name: str) -> list[dict[str, Any]]:
    workbook_bytes = io.BytesIO(zf.read(file_name))
    workbook = load_workbook(workbook_bytes, read_only=True, data_only=True)
    sheets: list[dict[str, Any]] = []
    for worksheet in workbook.worksheets:
        headers: list[str] = []
        for first_row in worksheet.iter_rows(min_row=1, max_row=1, values_only=True):
            headers = [str(cell).strip() for cell in first_row if cell is not None]
        sheets.append(
            {
                "workbook_name": file_name,
                "sheet_name": worksheet.title,
                "max_row": worksheet.max_row or 0,
                "max_column": worksheet.max_column or 0,
                "headers": headers[:24],
            }
        )
    workbook.close()
    return sheets


def _flatten_payload(payload: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            lines.extend(_flatten_payload(value, next_prefix))
        return lines
    if isinstance(payload, list):
        for index, value in enumerate(payload):
            next_prefix = f"{prefix}[{index}]"
            lines.extend(_flatten_payload(value, next_prefix))
        return lines
    label = prefix or "value"
    lines.append(f"{label}: {payload}")
    return lines


def _chunk_text(text: str, chunk_size: int = 420) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.splitlines() if paragraph.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    buffer: list[str] = []
    current_size = 0
    for paragraph in paragraphs:
        paragraph_size = len(paragraph) + 1
        if buffer and current_size + paragraph_size > chunk_size:
            chunks.append("\n".join(buffer))
            buffer = [paragraph]
            current_size = paragraph_size
        else:
            buffer.append(paragraph)
            current_size += paragraph_size
    if buffer:
        chunks.append("\n".join(buffer))
    return chunks


def _insert_source_asset(
    conn: sqlite3.Connection,
    asset_name: str,
    asset_type: str,
    row_count: int,
    summary: dict[str, Any],
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO source_assets (asset_name, asset_type, row_count, summary_json, imported_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (asset_name, asset_type, row_count, json.dumps(summary, ensure_ascii=False), _utc_now()),
    )


def _insert_policy_rules(conn: sqlite3.Connection) -> None:
    for rule in DEFAULT_POLICY_RULES:
        conn.execute(
            """
            INSERT OR REPLACE INTO policy_rules (
                scene_code, title, required_slots_json, required_doc_types_json, boundary, manual_review_triggers_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                rule["scene_code"],
                rule["title"],
                json.dumps(rule["required_slots"], ensure_ascii=False),
                json.dumps(rule["required_doc_types"], ensure_ascii=False),
                rule["boundary"],
                json.dumps(rule["manual_review_triggers"], ensure_ascii=False),
            ),
        )


def _upsert_metadata(conn: sqlite3.Connection, index_key: str, index_value: Any, summary: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO metadata_index (index_key, index_value, summary_json)
        VALUES (?, ?, ?)
        """,
        (index_key, str(index_value), json.dumps(summary, ensure_ascii=False)),
    )


def _build_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for table_name in ["products", "knowledge_docs", "doc_chunks", "eval_cases", "field_specs", "real_doc_checklist"]:
        summary[table_name] = conn.execute(f"SELECT COUNT(*) AS count FROM {table_name}").fetchone()["count"]
    summary["brands"] = conn.execute("SELECT COUNT(DISTINCT brand) AS count FROM products").fetchone()["count"]
    summary["categories"] = conn.execute("SELECT COUNT(DISTINCT category) AS count FROM products").fetchone()["count"]
    summary["pending_real_docs"] = conn.execute(
        "SELECT COUNT(*) AS count FROM real_doc_checklist WHERE status IN ('待收集', '待替换', '待补充')"
    ).fetchone()["count"]
    return summary


def seed_database(
    db_path: Path | str = DEFAULT_DB_PATH,
    package_path: Path | str = DEFAULT_PACKAGE_PATH,
    force: bool = True,
) -> dict[str, Any]:
    db_path = Path(db_path)
    package_path = Path(package_path)
    if not package_path.exists():
        raise FileNotFoundError(f"RAG 数据包不存在：{package_path}")

    with zipfile.ZipFile(package_path) as zf:
        products = _read_csv_from_zip(zf, "sku_master_60.csv")
        knowledge_docs = _read_jsonl_from_zip(zf, "rag_source_docs_v2.jsonl")
        eval_cases = _read_csv_from_zip(zf, "eval_batch1_priority5.csv")
        field_specs = _read_json_from_zip(zf, "field_specs_priority5.json")
        real_doc_checklist = _read_csv_from_zip(zf, "real_doc_checklist.csv")
        workbook_sheets = _read_workbook_summary(zf, "跨境进口家电AI客服_RAG底稿深化_v2.xlsx")

    conn = _connect(db_path)
    create_schema(conn)
    if force:
        _clear_seed_tables(conn)

    _insert_source_asset(
        conn,
        "跨境进口家电AI客服_RAG底稿深化_v2.xlsx",
        "xlsx",
        len(workbook_sheets),
        {"sheet_count": len(workbook_sheets), "sheet_names": [sheet["sheet_name"] for sheet in workbook_sheets]},
    )
    _insert_source_asset(
        conn,
        "sku_master_60.csv",
        "csv",
        len(products),
        {
            "brand_count": len({row.get("品牌") for row in products}),
            "category_count": len({row.get("类目") for row in products}),
        },
    )
    _insert_source_asset(
        conn,
        "rag_source_docs_v2.jsonl",
        "jsonl",
        len(knowledge_docs),
        {"doc_types": sorted({doc.get("doc_type") for doc in knowledge_docs})},
    )
    _insert_source_asset(
        conn,
        "eval_batch1_priority5.csv",
        "csv",
        len(eval_cases),
        {"priority_topics": sorted({row.get("优先主题") for row in eval_cases})},
    )
    _insert_source_asset(
        conn,
        "field_specs_priority5.json",
        "json",
        len(field_specs),
        {"priority_topics": sorted({row.get("priority_topic") for row in field_specs})},
    )
    _insert_source_asset(
        conn,
        "real_doc_checklist.csv",
        "csv",
        len(real_doc_checklist),
        {"status_breakdown": dict(Counter(row.get("状态") for row in real_doc_checklist))},
    )

    for sheet in workbook_sheets:
        conn.execute(
            """
            INSERT OR REPLACE INTO workbook_sheets (
                workbook_name, sheet_name, max_row, max_column, headers_json
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                sheet["workbook_name"],
                sheet["sheet_name"],
                sheet["max_row"],
                sheet["max_column"],
                json.dumps(sheet["headers"], ensure_ascii=False),
            ),
        )

    for row in products:
        conn.execute(
            """
            INSERT OR REPLACE INTO products (
                sku_id, brand_id, brand, category_id, category, model, product_name, subcategory,
                origin_country, target_region, rated_voltage, rated_frequency, plug_type, power_watt,
                certification_mark, dimensions, install_requirements, risk_level, warranty_mode,
                warranty_note, support_topics, high_risk_topics, must_use_rag, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("sku_id"),
                row.get("brand_id"),
                row.get("品牌"),
                row.get("category_id"),
                row.get("类目"),
                row.get("型号"),
                row.get("商品名"),
                row.get("子类"),
                row.get("品牌来源地"),
                row.get("目标区域版"),
                row.get("额定电压"),
                row.get("额定频率"),
                row.get("插头类型"),
                row.get("功率W"),
                row.get("认证标识"),
                row.get("尺寸"),
                row.get("安装/使用要求"),
                row.get("风险级别"),
                row.get("保修模式"),
                row.get("保修备注"),
                row.get("高频客服需求"),
                row.get("高风险知识"),
                row.get("必须RAG"),
                json.dumps(row, ensure_ascii=False),
            ),
        )

    chunk_count = 0
    for doc in knowledge_docs:
        conn.execute(
            """
            INSERT OR REPLACE INTO knowledge_docs (
                doc_id, doc_type, domain, title, priority_topic, source_type, replace_with_real_doc,
                risk_level, sku_id, brand, category, model, country_scope_json, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc.get("doc_id"),
                doc.get("doc_type"),
                doc.get("domain"),
                doc.get("title"),
                doc.get("priority_topic"),
                doc.get("source_type"),
                doc.get("replace_with_real_doc"),
                doc.get("risk_level"),
                doc.get("sku_id"),
                doc.get("brand"),
                doc.get("category"),
                doc.get("model"),
                json.dumps(doc.get("country_scope", []), ensure_ascii=False),
                json.dumps(doc, ensure_ascii=False),
            ),
        )

        flattened = "\n".join(_flatten_payload(doc))
        for chunk_index, chunk_text in enumerate(_chunk_text(flattened), start=1):
            chunk_count += 1
            conn.execute(
                """
                INSERT OR REPLACE INTO doc_chunks (
                    chunk_id, doc_id, chunk_index, topic, doc_type, risk_level, sku_id,
                    searchable_text, chunk_text, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{doc.get('doc_id')}#{chunk_index}",
                    doc.get("doc_id"),
                    chunk_index,
                    doc.get("priority_topic"),
                    doc.get("doc_type"),
                    doc.get("risk_level"),
                    doc.get("sku_id"),
                    chunk_text.lower(),
                    chunk_text,
                    json.dumps(
                        {
                            "title": doc.get("title"),
                            "brand": doc.get("brand"),
                            "category": doc.get("category"),
                            "model": doc.get("model"),
                        },
                        ensure_ascii=False,
                    ),
                ),
            )

    for row in eval_cases:
        conn.execute(
            """
            INSERT OR REPLACE INTO eval_cases (
                case_id, priority_topic, query, sku_id, expected_action, required_slots, required_docs,
                tool_required, must_refuse_without_rag, gold_rule, risk_level, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("case_id"),
                row.get("优先主题"),
                row.get("query"),
                row.get("sku_id"),
                row.get("预期动作"),
                row.get("必需槽位"),
                row.get("必需文档"),
                row.get("是否调用工具"),
                row.get("缺RAG是否必须拒答/追问"),
                row.get("Gold rule"),
                row.get("风险级别"),
                json.dumps(row, ensure_ascii=False),
            ),
        )

    for row in field_specs:
        conn.execute(
            """
            INSERT OR REPLACE INTO field_specs (
                field_id, priority_topic, field_group, field_name, data_type, required_scope,
                definition, rule_text, example, source_of_truth, validation, conflict_rule,
                source_doc, answer_boundary, resolution_rule, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("field_id"),
                row.get("priority_topic"),
                row.get("field_group"),
                row.get("field_name"),
                row.get("data_type"),
                row.get("required_scope"),
                row.get("definition"),
                row.get("rule"),
                row.get("example"),
                row.get("source_of_truth"),
                row.get("validation"),
                row.get("conflict_rule"),
                row.get("source_doc"),
                row.get("answer_boundary"),
                row.get("resolution_rule"),
                json.dumps(row, ensure_ascii=False),
            ),
        )

    for row in real_doc_checklist:
        conn.execute(
            """
            INSERT OR REPLACE INTO real_doc_checklist (
                check_id, priority_topic, doc_name, doc_type, granularity, sku_id, brand, category,
                region, real_source, owner, file_format, key_fields, risk_level, status,
                refresh_frequency, launch_boundary, source_type, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.get("check_id"),
                row.get("优先主题"),
                row.get("文档名称"),
                row.get("文档类型"),
                row.get("颗粒度"),
                row.get("sku_id"),
                row.get("品牌"),
                row.get("类目"),
                row.get("区域"),
                row.get("真实来源"),
                row.get("owner"),
                row.get("格式"),
                row.get("关键字段"),
                row.get("风险级别"),
                row.get("状态"),
                row.get("刷新频率"),
                row.get("上线边界"),
                row.get("source_type"),
                json.dumps(row, ensure_ascii=False),
            ),
        )

    _insert_policy_rules(conn)

    topic_breakdown = Counter(row.get("优先主题") for row in eval_cases)
    _upsert_metadata(conn, "package_path", package_path, {"package_path": str(package_path)})
    _upsert_metadata(conn, "sku_count", len(products), {"table": "products"})
    _upsert_metadata(conn, "doc_count", len(knowledge_docs), {"table": "knowledge_docs"})
    _upsert_metadata(conn, "doc_chunk_count", chunk_count, {"table": "doc_chunks"})
    _upsert_metadata(conn, "eval_count", len(eval_cases), {"table": "eval_cases", "topics": topic_breakdown})
    _upsert_metadata(
        conn,
        "field_spec_count",
        len(field_specs),
        {"table": "field_specs", "topics": sorted({row.get("priority_topic") for row in field_specs})},
    )
    _upsert_metadata(
        conn,
        "pending_real_doc_count",
        sum(1 for row in real_doc_checklist if row.get("状态") in {"待收集", "待替换", "待补充"}),
        {"table": "real_doc_checklist"},
    )

    conn.commit()
    summary = _build_summary(conn)
    conn.close()
    return {
        "db_path": str(db_path),
        "package_path": str(package_path),
        "seeded_at": _utc_now(),
        **summary,
    }


def get_database_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    db_path = Path(db_path)
    if not db_path.exists():
        return {"db_path": str(db_path), "ready": False}
    conn = _connect(db_path)
    try:
        summary = _build_summary(conn)
        summary["ready"] = True
        summary["db_path"] = str(db_path)
        return summary
    finally:
        conn.close()


def ensure_seeded(
    db_path: Path | str = DEFAULT_DB_PATH,
    package_path: Path | str = DEFAULT_PACKAGE_PATH,
    force: bool = False,
) -> dict[str, Any]:
    db_path = Path(db_path)
    if force or not db_path.exists():
        return seed_database(db_path=db_path, package_path=package_path, force=True)

    summary = get_database_summary(db_path)
    if not summary.get("ready"):
        return seed_database(db_path=db_path, package_path=package_path, force=True)
    if summary.get("products", 0) == 0 or summary.get("knowledge_docs", 0) == 0:
        return seed_database(db_path=db_path, package_path=package_path, force=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="将跨境家电 RAG 数据包导入本地 SQLite")
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE_PATH), help="RAG ZIP 包路径")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite 输出路径")
    parser.add_argument("--force", action="store_true", help="重新导入并覆盖静态种子表")
    args = parser.parse_args()

    summary = ensure_seeded(db_path=args.db, package_path=args.package, force=args.force)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
