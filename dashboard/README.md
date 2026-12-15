# Review Sentiment Dashboard

A plain HTML/CSS/JavaScript dashboard served by Node.js. Python is used only to load and invoke the repository's saved scikit-learn pipelines.

## Run

```bash
python -m pip install pandas scikit-learn joblib jupyter nbconvert
node dashboard/server.js
```

Open http://localhost:3000.

The dashboard supports the saved ensemble and SVM pipelines, single reviews, CSV batch upload and downloadable results. CSV input must include a `Review` column; `Ratings` is optional for the SVM pipeline and defaults to 3 when absent.

If either model is missing and `data.csv` is available, the server runs `python setup_model.py`, which executes the existing notebooks. The notebooks now save their artifacts under `Model/`. If the dataset is missing, setup stops rather than inventing training data.
