"""Load the repository's saved review-classification pipelines."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
# fmt: off
"""Load the repository's saved review-classification pipelines."""
import json,sys
from pathlib import Path
import joblib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def main():
    data=json.load(sys.stdin); model_name=data.get("model","ensemble")
    filename="sentiment_analysis_model.pkl" if model_name=="ensemble" else "svm_sentiment_svm_model.pkl"
    model_path=ROOT/"Model"/filename
    if not model_path.is_file() or model_path.stat().st_size<100:
        raise RuntimeError("Saved model artifact is missing or invalid: Model/"+filename)
    model=joblib.load(model_path); rows=data.get("items",[])
    frame=pd.DataFrame([{"Review":str(x.get("review","")),"Ratings":int(x.get("rating") or 3)} for x in rows])
    if not len(frame) or any(not x.strip() for x in frame["Review"]): raise ValueError("Every row must contain review text.")
    predictions=model.predict(frame if model_name=="svm" else frame["Review"])
    scores=model.predict_proba(frame if model_name=="svm" else frame["Review"]) if hasattr(model,"predict_proba") else None
    results=[]
    for i,(item,pred) in enumerate(zip(rows,predictions)):
        row={"index":i,"review":item.get("review",""),"rating":item.get("rating",""),"prediction":str(pred)}
        if scores is not None: row["class_scores"]={str(c):float(v) for c,v in zip(model.classes_,scores[i])}
        results.append(row)
    print(json.dumps({"model":model_name,"count":len(results),"results":results},ensure_ascii=False))
if __name__=="__main__":
    try: main()
    except Exception as exc: print(json.dumps({"error":str(exc)}))

# fmt: on
