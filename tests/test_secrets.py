from issuegate import secrets


def test_launcher_can_disable_deepseek_secret_file_fallback(tmp_path, monkeypatch):
    secrets_file = tmp_path / "secrets.env"
    secrets_file.write_text("DEEPSEEK_API_KEY=file-fixture-key\n", encoding="utf-8")
    monkeypatch.setattr(secrets, "SECRETS_FILE", secrets_file)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ISSUEGATE_DISABLE_DEEPSEEK_SECRET_FILE", "1")

    assert secrets.deepseek_api_key() is None


def test_environment_key_remains_available_when_file_fallback_is_disabled(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "launcher-fixture-key")
    monkeypatch.setenv("ISSUEGATE_DISABLE_DEEPSEEK_SECRET_FILE", "1")

    assert secrets.deepseek_api_key() == "launcher-fixture-key"
