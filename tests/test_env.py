"""The .env file is read without extra packages, and real environment variables win."""
import os
import tempfile

from nlp.env import load_env


def test_env_file_is_loaded_but_never_overrides_real_variables():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, ".env")
        with open(f, "w", encoding="utf-8-sig") as fh:  # BOM like Windows Notepad can add
            fh.write('# comment\nXAI_TEST_A=abc123\nexport XAI_TEST_B = "quoted"\nXAI_TEST_C=\nXAI_TEST_D=from_file\n')
        os.environ["XAI_TEST_D"] = "already_set"
        for k in ("XAI_TEST_A", "XAI_TEST_B", "XAI_TEST_C"):
            os.environ.pop(k, None)
        assert load_env(f) is True
        assert os.environ["XAI_TEST_A"] == "abc123"
        assert os.environ["XAI_TEST_B"] == "quoted"
        assert "XAI_TEST_C" not in os.environ          # empty value = not set
        assert os.environ["XAI_TEST_D"] == "already_set"
        assert load_env(os.path.join(d, "missing.env")) is False
