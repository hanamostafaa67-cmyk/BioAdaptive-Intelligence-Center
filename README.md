# Smart Farming ML Starter

This starter project supports the vertical farming part of the Adaptive Agricultural Research Center ML workflow.

Workflow:
1. Simulate/export vertical farming data from Grasshopper to `data/vertical_farming_gh.csv`
2. Train an unsupervised K-Means clustering model and save a `.pkl` model bundle
3. Run a Flask API that loads the `.pkl`
4. Call the API from Grasshopper and Node-RED
5. Use Streamlit for dashboard/data visualization

## Final ML evidence

- Louvre facade: **Random Forest**, strict unseen-days holdout, **98.0% accuracy**, **98.0% weighted F1**, and **198/202 correct predictions**. The fair result excludes `solar_score` because it directly defines the target bands. Decision Tree is retained only as an explainability reference.
- Vertical farming: **K-Means**, silhouette **0.190**, adjusted Rand index **0.724**, mapped agreement **88.1%**, and **7/7 matched condition modes**. Close clusters are acceptable because overlapping stresses can still require different control actions.

Full presentation copy is in `reports/final_ml_evidence_summary.md`.

Quick test without Grasshopper:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/make_sample_gh_csv.py
python scripts/train_vertical_farming_from_gh.py
python api/farming_api.py
```

Then open another terminal:
```bash
python scripts/test_api_request.py
```

Main files:
- `grasshopper_python/export_csv_component.py` — paste into GH Python component to export CSV
- `scripts/train_vertical_farming_from_gh.py` — trains model and creates `.pkl`
- `api/farming_api.py` — API used by both Grasshopper and Node-RED
- `grasshopper_python/predict_api_component.py` — paste into GH Python component to call API
- `node_red/function_before_http.js` and `node_red/function_after_http.js` — paste into Node-RED function nodes
- `dashboard/app.py` — Streamlit dashboard
