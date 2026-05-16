from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reports.writers import write_json, write_markdown

DEFAULT_CONFIGS = [
    "configs/train/radiomics_logreg.yml",
    "configs/train/roi_2p5d_resnet18.yml",
    "configs/train/roi_2p5d_convnext_tiny.yml",
    "configs/train/roi_2p5d_convnext_small.yml",
    "configs/train/roi_2p5d_convnext_nano.yml",
    "configs/train/roi_2p5d_efficientnet_b0.yml",
    "configs/train/roi_2p5d_efficientnetv2_t.yml",
    "configs/train/roi_2p5d_resnext50_32x4d.yml",
    "configs/train/roi_2p5d_swin_tiny.yml",
    "configs/train/roi_2p5d_focalnet_tiny.yml",
    "configs/train/roi_2p5d_densenet121.yml",
    "configs/train/roi_2p5d_mobilenetv3_small.yml",
]


def _report_name(config_path: str) -> str:
    return Path(config_path).stem.replace("roi_2p5d_", "roi_") + "_fold0.json"


def _train_command(config_path: str, output_dir: Path) -> list[str]:
    output = output_dir / _report_name(config_path)
    if Path(config_path).name == "radiomics_logreg.yml":
        return [
            sys.executable,
            "scripts/train_radiomics.py",
            "--config",
            config_path,
            "--output",
            str(output),
            "--fold",
            "0",
        ]
    return [
        sys.executable,
        "scripts/train_roi_classifier.py",
        "--config",
        config_path,
        "--output",
        str(output),
        "--fold",
        "0",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train paper-backed downloadable single-model fold-0 baselines.")
    parser.add_argument("--output-dir", default="artifacts/reports/fold0_sweep")
    parser.add_argument("--summary", default="artifacts/reports/fold0_model_sweep_summary.json")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("configs", nargs="*", default=DEFAULT_CONFIGS)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for config_path in args.configs:
        report_path = output_dir / _report_name(config_path)
        if args.skip_existing and report_path.exists():
            rows.append({"config": config_path, "report": str(report_path), "status": "skipped_existing"})
            continue
        command = _train_command(config_path, output_dir)
        started_at = datetime.now(UTC).isoformat()
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        rows.append(
            {
                "config": config_path,
                "report": str(report_path),
                "command": command,
                "status": "completed" if completed.returncode == 0 else "failed",
                "returncode": completed.returncode,
                "started_at": started_at,
                "completed_at": datetime.now(UTC).isoformat(),
                "stdout_tail": completed.stdout[-4000:],
                "stderr_tail": completed.stderr[-4000:],
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "output_dir": str(output_dir),
        "runs": rows,
    }
    write_json(args.summary, summary)
    write_markdown(
        Path(args.summary).with_suffix(".md"),
        "Fold 0 Model Sweep Summary",
        {
            "Runs": "\n".join(
                f"- {row['status']}: {row['config']} -> {row['report']}" for row in rows
            ),
            "Summary JSON": f"```json\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n```",
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all(row["status"] in {"completed", "skipped_existing"} for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
