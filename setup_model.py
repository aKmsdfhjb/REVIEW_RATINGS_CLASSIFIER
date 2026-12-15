"""Execute the existing review-classifier notebooks if saved pipelines are absent."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    ROOT / "Model/sentiment_analysis_model.pkl",
    ROOT / "Model/svm_sentiment_svm_model.pkl",
]


def main():
    if all(path.is_file() and path.stat().st_size > 100 for path in REQUIRED):
        print("Both saved review models are available.")
        return

    dataset = ROOT / "data.csv"
    if not dataset.is_file() or dataset.stat().st_size < 10:
        raise SystemExit(
            "Training is blocked: data.csv is missing or empty. "
            "Restore the original labelled dataset before running the notebooks."
        )

    for notebook in ("Notebook/NB.ipynb", "Notebook/using SVM.ipynb"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                notebook,
            ],
            cwd=ROOT,
            check=True,
        )

    missing = [
        path.name
        for path in REQUIRED
        if not path.is_file() or path.stat().st_size <= 100
    ]
    if missing:
        raise SystemExit(
            "Notebook execution did not create: " + ", ".join(missing)
        )
    print("Both review-classification models were trained and saved.")


if __name__ == "__main__":
    main()
