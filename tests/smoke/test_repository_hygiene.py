from pathlib import Path


def test_gitignore_excludes_local_datasets_and_planning_artifacts():
    text = Path(".gitignore").read_text(encoding="utf-8")
    for pattern in ["LIDC-IDRI/", "LDNb/", ".specify/", "specs/"]:
        assert pattern in text
