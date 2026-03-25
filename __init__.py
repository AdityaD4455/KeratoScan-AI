import os, json, uuid
from flask import (Blueprint, render_template, request, redirect,
                   url_for, flash, send_file, current_app, jsonify)
from werkzeug.utils import secure_filename
from app.models.database import Patient, Prediction
from app import db
from app.ml.predictor import predict, predict_from_image, get_feature_names
from app.utils.pdf_generator import generate_report

predict_bp = Blueprint('predict', __name__)

ALLOWED = {'png','jpg','jpeg','tiff','bmp'}

def _allowed(fname):
    return '.' in fname and fname.rsplit('.',1)[1].lower() in ALLOWED

def _save_prediction(patient_id, method, model_name, result, input_vals=None, img_file=None):
    proba = result.get('probabilities', {})
    p = Prediction(
        patient_id      = patient_id,
        method          = method,
        model_used      = model_name,
        predicted_class = result['predicted_class'],
        confidence      = result['confidence'],
        risk_level      = result['risk_level'],
        prob_normal     = proba.get('Normal', 0),
        prob_subclinical= proba.get('Subclinical', 0),
        prob_earlyKC    = proba.get('EarlyKC', 0),
        prob_advancedKC = proba.get('AdvancedKC', 0),
        input_values    = json.dumps(input_vals) if input_vals else None,
        image_filename  = img_file,
    )
    db.session.add(p)
    db.session.commit()
    return p


# ─────────────── VALUES INPUT ───────────────────────────────────
@predict_bp.route('/predict/values', methods=['GET','POST'])
def predict_values():
    cfg      = current_app.config
    patients = Patient.query.order_by(Patient.full_name).all()

    if request.method == 'POST':
        pid_form  = request.form.get('patient_id', type=int)
        model_name = request.form.get('model_name', 'ensemble')
        feat_names = get_feature_names()

        values = {}
        for f in feat_names:
            try:
                values[f] = float(request.form.get(f, 0))
            except (ValueError, TypeError):
                values[f] = 0.0

        try:
            result = predict(values, model_name)
        except Exception as e:
            flash(f'Prediction error: {e}', 'danger')
            return redirect(url_for('predict.predict_values'))

        patient = Patient.query.get(pid_form) if pid_form else None
        if not patient:
            # Create a temporary anonymous patient
            patient = Patient(
                patient_id = 'KS-ANON-' + str(uuid.uuid4())[:6].upper(),
                full_name  = request.form.get('patient_name','Anonymous') or 'Anonymous',
                age        = int(values.get('Age (yr)', 0)) or None,
            )
            db.session.add(patient); db.session.commit()

        pred = _save_prediction(patient.id, 'values', model_name, result, values)
        flash('Prediction complete!', 'success')
        return redirect(url_for('predict.prediction_result', pred_id=pred.id))

    return render_template('predict/values.html',
                           patients=patients,
                           feature_groups=cfg['FEATURE_GROUPS'],
                           feature_defaults=cfg['FEATURE_DEFAULTS'])


# ─────────────── IMAGE INPUT ────────────────────────────────────
@predict_bp.route('/predict/image', methods=['GET','POST'])
def predict_image():
    patients = Patient.query.order_by(Patient.full_name).all()

    if request.method == 'POST':
        pid_form   = request.form.get('patient_id', type=int)
        model_name = request.form.get('model_name', 'ensemble')

        if 'corneal_image' not in request.files:
            flash('No image file uploaded.', 'danger')
            return redirect(request.url)

        file = request.files['corneal_image']
        if file.filename == '' or not _allowed(file.filename):
            flash('Invalid file type. Upload PNG, JPG, TIFF, or BMP.', 'danger')
            return redirect(request.url)

        fname  = str(uuid.uuid4())[:8] + '_' + secure_filename(file.filename)
        fpath  = os.path.join(current_app.config['UPLOAD_FOLDER'], fname)
        file.save(fpath)

        try:
            result = predict_from_image(fpath, model_name)
        except Exception as e:
            flash(f'Image analysis error: {e}', 'danger')
            return redirect(url_for('predict.predict_image'))

        patient = Patient.query.get(pid_form) if pid_form else None
        if not patient:
            patient = Patient(
                patient_id = 'KS-IMG-' + str(uuid.uuid4())[:6].upper(),
                full_name  = request.form.get('patient_name','Image Patient') or 'Image Patient',
            )
            db.session.add(patient); db.session.commit()

        pred = _save_prediction(
            patient.id, 'image', model_name, result,
            input_vals=result.get('estimated_features'),
            img_file=fname,
        )
        flash('Image analysis complete!', 'success')
        return redirect(url_for('predict.prediction_result', pred_id=pred.id))

    return render_template('predict/image.html', patients=patients)


# ─────────────── RESULT PAGE ────────────────────────────────────
@predict_bp.route('/predict/result/<int:pred_id>')
def prediction_result(pred_id):
    pred    = Prediction.query.get_or_404(pred_id)
    patient = pred.patient
    cfg     = current_app.config
    proba   = pred.proba_dict()

    input_vals = {}
    if pred.input_values:
        try: input_vals = json.loads(pred.input_values)
        except: pass

    return render_template('predict/result.html',
                           pred=pred, patient=patient,
                           proba=json.dumps(proba),
                           input_vals=input_vals,
                           class_colors=cfg['CLASS_COLORS'],
                           risk_colors=cfg['RISK_COLORS'])


# ─────────────── PDF REPORT ─────────────────────────────────────
@predict_bp.route('/predict/report/<int:pred_id>')
def download_report(pred_id):
    pred    = Prediction.query.get_or_404(pred_id)
    patient = pred.patient
    cfg     = current_app.config

    reports_dir = os.path.join(cfg['DATA_DIR'], '..', 'static', 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    report_name = f'report_{pred_id}_{patient.patient_id}.pdf'
    report_path = os.path.join(reports_dir, report_name)

    try:
        generate_report(patient, pred, report_path)
    except Exception as e:
        flash(f'Report generation failed: {e}', 'danger')
        return redirect(url_for('predict.prediction_result', pred_id=pred_id))

    return send_file(report_path, as_attachment=True,
                     download_name=f'KeratoScan_Report_{patient.patient_id}_{pred_id}.pdf',
                     mimetype='application/pdf')


# ─────────────── ALL PREDICTIONS ────────────────────────────────
@predict_bp.route('/predictions')
def all_predictions():
    page  = request.args.get('page',1,type=int)
    preds = (Prediction.query
             .order_by(Prediction.created_at.desc())
             .paginate(page=page, per_page=20, error_out=False))
    return render_template('predict/list.html', preds=preds)
