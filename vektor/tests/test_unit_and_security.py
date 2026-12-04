"""Automated unit and security tests for Vektor."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.api import api
from src.document_loader import load_document, split_documents
from src.mcp_server import python_eval_math
from src.memory_store import delete_note, query_notes, save_note, update_note
from src.web_tools import validate_public_url


def test_document_loader_and_chunking(tmp_path: Path):
    sample = tmp_path / "notes.txt"
    sample.write_text("First paragraph about RAG.\n\nSecond paragraph about MCP.", encoding="utf-8")

    docs = load_document(sample)
    assert len(docs) == 1
    assert docs[0].metadata == {"source": "notes.txt", "page": 1}

    chunks = split_documents(docs, chunk_size=30, chunk_overlap=5)
    assert len(chunks) >= 2
    assert all(c.metadata["source"] == "notes.txt" for c in chunks)

    bad_file = tmp_path / "malware.exe"
    bad_file.write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(bad_file)


def test_safe_math_and_injection_blocking():
    assert python_eval_math("(10 + 5) * 2") == "(10 + 5) * 2 = 30"
    assert "Division by zero" in python_eval_math("10 / 0")
    assert "Error" in python_eval_math("__import__('os').system('ls')")
    assert "Error" in python_eval_math("open('/etc/passwd').read()")


def test_sqlite_memory_crud_and_sql_injection(tmp_path: Path):
    db_file = tmp_path / "test_memory.db"

    saved = save_note("User likes Python", category="preference", db_path=db_file)
    assert saved["id"] == 1

    # Attempt SQL injection in query and content
    malicious = "test'); DROP TABLE notes; --"
    assert query_notes(keyword=malicious, db_path=db_file) == []

    # Table must still exist and work normally
    updated = update_note(saved["id"], "User loves Python and FastAPI", db_path=db_file)
    assert updated is not None
    assert "FastAPI" in updated["content"]

    assert delete_note(saved["id"], db_path=db_file) is True
    assert delete_note(saved["id"], db_path=db_file) is False


def test_ssrf_protection():
    blocked_urls = [
        "http://127.0.0.1:8000/admin",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
    ]
    for url in blocked_urls:
        with pytest.raises(ValueError):
            validate_public_url(url)

    assert validate_public_url("https://example.com") == "https://example.com"


def test_api_validation_and_no_hardcoded_keys():
    client = TestClient(api)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    bad_upload = client.post("/api/upload", files={"file": ("evil.exe", b"123", "application/octet-stream")})
    assert bad_upload.status_code == 400

    bad_session = client.post("/api/chat", json={"message": "hello", "session_id": "../escape"})
    assert bad_session.status_code == 422

    empty_msg = client.post("/api/chat", json={"message": "", "session_id": "valid_user"})
    assert empty_msg.status_code == 422

    # Ensure no Google API key pattern ("AIza...") is hardcoded in any src/ file
    src_dir = Path(__file__).resolve().parent.parent / "src"
    for py_file in src_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "AIza" not in content, f"Possible hardcoded API key in {py_file.name}"
