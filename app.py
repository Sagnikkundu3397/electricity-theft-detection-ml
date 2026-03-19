import os
import sys
import numpy as np  # type: ignore[import]
import pandas as pd  # type: ignore[import]

from flask import Flask, request, render_template, jsonify, send_from_directory  # type: ignore[import]

# Add the project root to sys.path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.pipeline.predict_pipeline import PredictPipeline, CustomData  # type: ignore[import]  # noqa: E402
from src.pipeline.train_pipeline import TrainPipeline                   # type: ignore[import]  # noqa: E402
from src.logger import logger                                            # type: ignore[import]  # noqa: E402

app = Flask(__name__)


@app.route("/reports/<path:filename>")
def serve_reports(filename):
    return send_from_directory(os.path.join(project_root, "reports"), filename)


# ── Lazy-load all comparison models once ────────────────────────────────────
_comp_models = None
_comp_scaler = None


def _get_comparison_models():
    """Train all 7 models on raw data for the /compare endpoint (lazy, cached)."""
    global _comp_models, _comp_scaler

    if _comp_models is not None:
        return _comp_models, _comp_scaler

    from sklearn.linear_model import LogisticRegression  # type: ignore[import]
    from sklearn.tree import DecisionTreeClassifier  # type: ignore[import]
    from sklearn.ensemble import (  # type: ignore[import]
        RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier)
    from sklearn.neighbors import KNeighborsClassifier  # type: ignore[import]
    from sklearn.preprocessing import StandardScaler  # type: ignore[import]
    from sklearn.model_selection import train_test_split  # type: ignore[import]

    DATA_PATH = os.path.join(project_root, 'data', 'raw', 'electricity_theft_data.csv')
    df = pd.read_csv(DATA_PATH)
    cols = [c for c in df.columns if c not in ['CONS_NO', 'FLAG']]
    df_num = df[cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    feat = pd.DataFrame({
        'mean':  df_num.mean(axis=1),
        'std':   df_num.std(axis=1),
        'max':   df_num.max(axis=1),
        'min':   df_num.min(axis=1),
        'zeros': (df_num == 0).sum(axis=1),
    })
    X = feat.values
    y = df['FLAG'].values

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)

    models = {
        'Logistic Regression': (
            LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42), True),
        'Decision Tree': (
            DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42), True),
        'Random Forest': (
            RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42), True),
        'AdaBoost':      (AdaBoostClassifier(n_estimators=100, random_state=42), True),
        'Gradient Boosting': (GradientBoostingClassifier(n_estimators=100, random_state=42), True),
        'KNN':           (KNeighborsClassifier(n_neighbors=5), True),
    }

    try:
        from xgboost import XGBClassifier  # type: ignore[import]
        models['XGBoost'] = (XGBClassifier(n_estimators=100,
                                           eval_metric='logloss', random_state=42), True)
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier  # type: ignore[import]
        models['CatBoost'] = (CatBoostClassifier(iterations=200, depth=6, verbose=0, random_seed=42), False)
    except ImportError:
        pass

    trained = {}
    for name, (mdl, needs_scale) in models.items():
        Xtr = X_tr_s if needs_scale else X_train
        mdl.fit(Xtr, y_train)
        trained[name] = {'model': mdl, 'scaled': needs_scale}

    _comp_models = trained
    _comp_scaler = scaler
    logger.info(f"Comparison models trained: {list(trained.keys())}")
    return _comp_models, _comp_scaler


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/train", methods=["GET"])
def train_route():
    try:
        pipeline = TrainPipeline()
        best_name, best_metrics, full_report = pipeline.run()
        return render_template(
            "train_result.html",
            best_model=best_name,
            metrics=best_metrics,
            report=full_report,
        )
    except Exception as e:
        return f"<h3>Training Failed</h3><p>{str(e)}</p>", 500


@app.route("/predict", methods=["GET", "POST"])
def predict_route():
    if request.method == "GET":
        return render_template("predict.html")

    try:
        mean = request.form.get("mean")
        std = request.form.get("std")
        min_v = request.form.get("min")
        max_v = request.form.get("max")
        zeros = request.form.get("zeros")

        if not all([mean, std, min_v, max_v, zeros]):
            return render_template("predict.html", error="All fields are required.")

        data = CustomData(
            mean=float(mean), std=float(std),
            min=float(min_v), max=float(max_v),
            zeros=int(zeros)
        )
        df_in = data.get_data_as_dataframe()
        pipeline = PredictPipeline()
        prediction, probability = pipeline.predict(df_in)

        res_class = "theft" if prediction[0] == 1 else "normal"
        result_txt = ("⚠️ ELECTRICITY THEFT DETECTED"
                      if prediction[0] == 1 else "✅ NORMAL CONSUMER")
        confidence = round(probability[0] * 100, 2)

        # ── Also run comparison models ─────────────────────────────────────
        comp_data = {}
        try:
            comp_models, comp_scaler = _get_comparison_models()
            vec = np.array([[float(mean), float(std), float(max_v), float(min_v), int(zeros)]])
            vec_s = comp_scaler.transform(vec)
            for name, entry in comp_models.items():
                mdl = entry['model']
                v = vec_s if entry['scaled'] else vec
                p = int(mdl.predict(v)[0])
                pr = float(mdl.predict_proba(v)[0][1])
                comp_data[name] = {
                    'label':    'THEFT' if p == 1 else 'Normal',
                    'is_theft': p == 1,
                    'pct':      round(pr * 100, 1),
                }
        except Exception as ce:
            logger.warning(f"Comparison models failed: {ce}")

        return render_template(
            "predict.html",
            result=result_txt,
            res_class=res_class,
            confidence=confidence,
            prediction=prediction[0],
            comp_data=comp_data,
            form_values={'mean': mean, 'std': std, 'min': min_v, 'max': max_v, 'zeros': zeros},
        )

    except Exception as e:
        return render_template("predict.html", error=f"Error: {str(e)}")


@app.route("/compare", methods=["POST"])
def compare_route():
    """JSON endpoint — returns all model predictions for AJAX calls."""
    try:
        data = request.get_json()
        mean = float(data['mean'])
        std = float(data['std'])
        max_v = float(data['max'])
        min_v = float(data['min'])
        zeros = int(data.get('zeros', 0))

        comp_models, comp_scaler = _get_comparison_models()
        vec = np.array([[mean, std, max_v, min_v, zeros]])
        vec_s = comp_scaler.transform(vec)

        results = {}
        for name, entry in comp_models.items():
            mdl = entry['model']
            v = vec_s if entry['scaled'] else vec
            p = int(mdl.predict(v)[0])
            pr = float(mdl.predict_proba(v)[0][1])
            results[name] = {'pred': p, 'pct': round(pr * 100, 1)}

        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
