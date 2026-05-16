from __future__ import annotations

from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_relative_path(path: str | Path, root: str | Path | None = None) -> str:
    p = Path(path).resolve()
    base = Path(root or Path.cwd()).resolve()
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return p.name


def artifact_path(*parts: str, root: str | Path = "artifacts") -> Path:
    return ensure_dir(Path(root).joinpath(*parts[:-1])) / parts[-1]


def benchmark_artifact_paths(output_json: str | Path) -> dict[str, Path]:
    output = Path(output_json)
    return {
        "json": output,
        "markdown": output.with_suffix(".md"),
        "predictions": output.with_name(output.stem + "_predictions.csv"),
        "roc": output.with_name(output.stem + "_roc.json"),
        "pr": output.with_name(output.stem + "_pr.json"),
        "threshold_analysis": output.with_name(output.stem + "_threshold_analysis.json"),
    }
