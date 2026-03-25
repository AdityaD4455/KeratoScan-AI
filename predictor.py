import json
import pandas as pd
import numpy as np
from flask import Blueprint, render_template, jsonify, request, current_app
from app.ml.predictor import get_results, get_importance
from app.models.database import Patient, Prediction
from app import db

analytics_bp = Blueprint('analytics', __name__)
api_bp       = Blueprint('api', __name__, url_prefix='/api')

DATASET_CACHE = {}

def _load_raw():
    if 'df' not in DATASET_CACHE:
        from config import Config
        DATASET_CACHE['df'] = pd.read_excel(
            Config.DATA_DIR + '/Keratoconus_Dataset_v2.xlsx',
            sheet_name='🔬 Raw Dataset', header=1
        )
    return DATASET_CACHE['df']

@analytics_bp.route('/analytics')
def analytics():
    results    = get_results() or {}
    importance = get_importance()
    return render_template('analytics.html', results=results, importance=importance)

# ── API: dashboard stats ─────────────────────────────────────────
@api_bp.route('/stats')
def stats():
    results = get_results() or {}
    best    = results.get('ensemble', list(results.values())[0]) if results else {}
    return jsonify({
        'total_patients':   Patient.query.count(),
        'total_predictions':Prediction.query.count(),
        'best_accuracy':    best.get('accuracy',0),
        'best_auc':         best.get('auc_roc') or 0,
    })

# ── API: class distribution ──────────────────────────────────────
@api_bp.route('/class-dist')
def class_dist():
    df = _load_raw()
    df = df[df['Group'].isin(['Normal','Subclinical','EarlyKC','AdvancedKC'])]
    counts = df['Group'].value_counts().reindex(['Normal','Subclinical','EarlyKC','AdvancedKC']).fillna(0)
    return jsonify(counts.to_dict())

# ── API: model results ───────────────────────────────────────────
@api_bp.route('/results')
def results():
    r = get_results() or {}
    return jsonify(r)

# ── API: feature importance ──────────────────────────────────────
@api_bp.route('/importance')
def importance():
    return jsonify(get_importance())

# ── API: explorer ────────────────────────────────────────────────
@api_bp.route('/explorer')
def explorer():
    feat  = request.args.get('feature','K-Max (D)')
    feat2 = request.args.get('feature2','BAD-D')
    df    = _load_raw()
    df    = df[df['Group'].isin(['Normal','Subclinical','EarlyKC','AdvancedKC'])]
    labels= ['Normal','Subclinical','EarlyKC','AdvancedKC']

    if feat not in df.columns:
        return jsonify({'error': 'Feature not found'}), 400

    box_data, scatter_data = {}, {}
    for grp in labels:
        sub  = df[df['Group']==grp][feat].dropna().tolist()
        if sub:
            box_data[grp] = {
                'values': sub[:200],
                'min':   round(float(np.min(sub)),3),
                'q1':    round(float(np.percentile(sub,25)),3),
                'median':round(float(np.median(sub)),3),
                'q3':    round(float(np.percentile(sub,75)),3),
                'max':   round(float(np.max(sub)),3),
                'mean':  round(float(np.mean(sub)),3),
                'std':   round(float(np.std(sub)),3),
            }
        if feat2 in df.columns:
            sub2 = df[df['Group']==grp][[feat,feat2]].dropna()
            scatter_data[grp] = {
                'x': sub2[feat].tolist()[:150],
                'y': sub2[feat2].tolist()[:150],
            }

    numeric = [c for c in df.select_dtypes(include=np.number).columns if c != 'KC Stage']
    return jsonify({'feature':feat,'feature2':feat2,
                    'box_data':box_data,'scatter_data':scatter_data,
                    'numeric_cols':numeric,'labels':labels})

# ── API: correlation ─────────────────────────────────────────────
@api_bp.route('/correlation')
def correlation():
    df  = _load_raw()
    imp = get_importance()
    top = [d['Feature'] for d in imp[:12] if d['Feature'] in df.columns]
    corr = df[top].corr().round(3)
    return jsonify({'labels': top, 'matrix': corr.values.tolist()})

# ── API: group stats ─────────────────────────────────────────────
@api_bp.route('/group-stats')
def group_stats():
    df     = _load_raw()
    df     = df[df['Group'].isin(['Normal','Subclinical','EarlyKC','AdvancedKC'])]
    imp    = get_importance()
    top8   = [d['Feature'] for d in imp[:8] if d['Feature'] in df.columns]
    stats  = {}
    for feat in top8:
        stats[feat] = {}
        for grp in ['Normal','Subclinical','EarlyKC','AdvancedKC']:
            sub = df[df['Group']==grp][feat].dropna()
            if len(sub):
                stats[feat][grp] = {
                    'mean': round(float(sub.mean()),3),
                    'std':  round(float(sub.std()),3),
                }
    return jsonify(stats)

# ── API: confusion matrix ────────────────────────────────────────
@api_bp.route('/confusion/<model_key>')
def confusion(model_key):
    r = get_results() or {}
    if model_key not in r:
        return jsonify({'error':'Not found'}),404
    return jsonify({
        'matrix': r[model_key].get('confusion_matrix',[]),
        'labels': ['Normal','Subclinical','EarlyKC','AdvancedKC'],
    })

# ── API: prediction endpoint (used by fetch calls) ───────────────
@api_bp.route('/predict', methods=['POST'])
def api_predict():
    from app.ml.predictor import predict as ml_predict
    data = request.get_json(force=True)
    model_name = data.pop('model_name','ensemble')
    try:
        result = ml_predict(data, model_name)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
