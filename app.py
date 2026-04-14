from __future__ import annotations

import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from customer_service import CustomerServiceOrchestrator
from seed_loader import DEFAULT_DB_PATH, DEFAULT_PACKAGE_PATH, ensure_seeded

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("AI_CS_DB_PATH", BASE_DIR / "data" / "ai_cs.db"))
PACKAGE_PATH = Path(os.environ.get("AI_CS_RAG_PACKAGE", DEFAULT_PACKAGE_PATH))
FORCE_SEED = os.environ.get("AI_CS_FORCE_SEED", "0") == "1"

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["JSON_AS_ASCII"] = False

BOOT_ERROR: str | None = None
SEED_SUMMARY: dict | None = None
service: CustomerServiceOrchestrator | None = None

try:
    SEED_SUMMARY = ensure_seeded(db_path=DB_PATH, package_path=PACKAGE_PATH, force=FORCE_SEED)
    service = CustomerServiceOrchestrator(db_path=DB_PATH)
except Exception as exc:  # pragma: no cover - boot failure surfaced to UI
    BOOT_ERROR = str(exc)
    SEED_SUMMARY = {"ready": False, "error": BOOT_ERROR, "db_path": str(DB_PATH), "package_path": str(PACKAGE_PATH)}


def _ensure_service() -> CustomerServiceOrchestrator:
    if service is None:
        raise RuntimeError(BOOT_ERROR or "Service not ready")
    return service


@app.get("/")
def index():
    if service is None:
        return render_template("index.html", bootstrap={"error": BOOT_ERROR, "seed_summary": SEED_SUMMARY})
    bootstrap = _ensure_service().bootstrap()
    bootstrap["seed_summary"] = SEED_SUMMARY
    bootstrap["server_managed_llm"] = True
    return render_template("index.html", bootstrap=bootstrap)


@app.get("/api/bootstrap")
def api_bootstrap():
    if service is None:
        return jsonify({"ok": False, "error": BOOT_ERROR, "seed_summary": SEED_SUMMARY}), 500
    bootstrap = _ensure_service().bootstrap()
    bootstrap["seed_summary"] = SEED_SUMMARY
    bootstrap["server_managed_llm"] = True
    return jsonify({"ok": True, **bootstrap})


@app.post("/api/chat")
def api_chat():
    if service is None:
        return jsonify({"ok": False, "error": BOOT_ERROR}), 500
    if request.content_type and "multipart/form-data" in request.content_type:
        session_id = request.form.get("session_id") or f"S-{uuid.uuid4().hex[:8]}"
        message = request.form.get("message", "")
        files = request.files.getlist("files")
        result = _ensure_service().chat(
            session_id=session_id,
            message=message,
            uploaded_files=files,
        )
    else:
        payload = request.get_json(silent=True) or {}
        session_id = payload.get("session_id") or f"S-{uuid.uuid4().hex[:8]}"
        result = _ensure_service().chat(
            session_id=session_id,
            message=payload.get("message", ""),
        )
    return jsonify({"ok": True, "session_id": session_id, **result})


@app.post("/api/evidence")
def api_evidence():
    if service is None:
        return jsonify({"ok": False, "error": BOOT_ERROR}), 500
    session_id = request.form.get("session_id") or f"S-{uuid.uuid4().hex[:8]}"
    form_data = {key: value for key, value in request.form.items() if key != "session_id"}
    files = request.files.getlist("files")
    result = _ensure_service().store_evidence(session_id=session_id, form_data=form_data, files=files)
    snapshot = _ensure_service().get_session_snapshot(session_id)
    return jsonify({"ok": True, "session_id": session_id, **result, "snapshot": snapshot})


@app.get("/api/session/<session_id>")
def api_session(session_id: str):
    if service is None:
        return jsonify({"ok": False, "error": BOOT_ERROR}), 500
    return jsonify({"ok": True, "snapshot": _ensure_service().get_session_snapshot(session_id)})


@app.get("/api/admin/overview")
def api_admin_overview():
    if service is None:
        return jsonify({"ok": False, "error": BOOT_ERROR}), 500
    return jsonify({"ok": True, "overview": _ensure_service().admin_overview()})


@app.post("/api/reset")
def api_reset():
    if service is None:
        return jsonify({"ok": False, "error": BOOT_ERROR}), 500
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    if session_id:
        _ensure_service().reset_session(session_id)
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
