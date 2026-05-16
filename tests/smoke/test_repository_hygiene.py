from pathlib import Path


def test_gitignore_excludes_local_datasets_and_speckit():
    text = Path(".gitignore").read_text(encoding="utf-8")
    for pattern in ["LIDC-IDRI/", "LDNb/", ".agents/", ".specify/", "specs/"]:
        assert pattern in text
