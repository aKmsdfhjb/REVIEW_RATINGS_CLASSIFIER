"""Load the repository's saved review-classification pipelines."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    payload = json.load(sys.stdin)
    model_name = payload.get("model", "ensemble")
    filename = (
        "sentiment_analysis_model.pkl"
        if model_name == "ensemble"
        else "svm_sentiment_svm_model.pkl"
    )
    model_path = ROOT / "Model" / filename

    if not model_path.is_file() or model_path.stat().st_size < 100:
        raise RuntimeError(
            "Saved model artifact is missing or invalid: Model/" + filename
        )

    model = joblib.load(model_path)
    rows = payload.get("items", [])
    frame = pd.DataFrame(
        [
            {
                "Review": str(item.get("review", "")),
                "Ratings": int(item.get("rating") or 3),
            }
            for item in rows
        ]
    )

    if frame.empty or any(not value.strip() for value in frame["Review"]):
        raise ValueError("Every row must contain review text.")

    model_input = frame if model_name == "svm" else frame["Review"]
    predictions = model.predict(model_input)
    scores = (
        model.predict_proba(model_input)
        if hasattr(model, "predict_proba")
        else None
    )

    results = []
    for index, (item, prediction) in enumerate(zip(rows, predictions)):
        result = {
            "index": index,
            "review": item.get("review", ""),
            "rating": item.get("rating", ""),
            "prediction": str(prediction),
        }
        if scores is not None:
            result["class_scores"] = {
                str(label): float(score)
                for label, score in zip(model.classes_, scores[index])
            }
        results.append(result)

    print(
        json.dumps(
            {
                "model": model_name,
                "count": len(results),
                "results": results,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
