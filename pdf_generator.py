from flask import Blueprint, render_template
from app.models.database import Patient, Prediction
from app import db
from app.ml.predictor import get_results, get_importance
import json

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def dashboard():
    results     = get_results() or {}
    importance  = get_importance()[:12]
    total_pts   = Patient.query.count()
    total_preds = Prediction.query.count()

    recent = (Prediction.query
              .order_by(Prediction.created_at.desc())
              .limit(6).all())

    class_dist = {}
    for cls in ['Normal','Subclinical','EarlyKC','AdvancedKC']:
        class_dist[cls] = Prediction.query.filter_by(predicted_class=cls).count()

    model_rows = []
    labels = {'random_forest':'Random Forest','svm':'SVM','xgboost':'XGBoost',
              'mlp':'MLP Neural Net','ensemble':'Voting Ensemble'}
    for k, v in results.items():
        model_rows.append({
            'key':      k,
            'name':     labels.get(k, k),
            'accuracy': v.get('accuracy', 0),
            'f1':       v.get('f1_weighted', 0),
            'auc':      v.get('auc_roc') or 0,
            'cv_mean':  v.get('cv_accuracy_mean', 0),
            'cv_std':   v.get('cv_accuracy_std', 0),
        })

    return render_template('dashboard.html',
                           total_pts=total_pts,
                           total_preds=total_preds,
                           recent=recent,
                           class_dist=json.dumps(class_dist),
                           model_rows=model_rows,
                           importance=json.dumps(importance),
                           results=results)
