from pathlib import Path

from issuegate import runtime
from issuegate.store import EvidenceStore


def test_default_runtime_paths_follow_data_dir_override(tmp_path, monkeypatch):
    root = tmp_path / "IssueGate-data"
    monkeypatch.setenv("ISSUEGATE_DATA_DIR", str(root))
    monkeypatch.delenv("ISSUEGATE_DB_PATH", raising=False)

    assert runtime.data_dir() == root
    assert runtime.database_path() == root / "issuegate.db"
    assert runtime.logs_dir() == root / "logs"
    assert runtime.cache_dir() == root / "cache"
    assert runtime.model_dir() == root / "models"
    assert root.is_dir()


def test_database_override_remains_available_for_server_and_tests(tmp_path, monkeypatch):
    configured = tmp_path / "server" / "custom.sqlite"
    monkeypatch.setenv("ISSUEGATE_DB_PATH", str(configured))

    store = EvidenceStore()

    assert Path(store.path) == configured
    assert configured.parent.is_dir()


def test_model_cache_configuration_is_under_runtime_directory(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    monkeypatch.setenv("ISSUEGATE_DATA_DIR", str(root))
    for name in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "SENTENCE_TRANSFORMERS_HOME", "TORCH_HOME"):
        monkeypatch.delenv(name, raising=False)

    model_root = runtime.configure_model_cache()

    assert model_root == root / "models"
    assert Path(__import__("os").environ["HF_HOME"]).is_relative_to(model_root)
    assert Path(__import__("os").environ["TORCH_HOME"]).is_relative_to(model_root)

