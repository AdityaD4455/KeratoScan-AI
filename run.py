from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify
from app.models.database import Patient, Prediction
from app import db
import uuid, json

patients_bp = Blueprint('patients', __name__)

def _gen_pid():
    return 'KS-' + str(uuid.uuid4())[:8].upper()

@patients_bp.route('/patients')
def list_patients():
    q    = request.args.get('q','').strip()
    page = request.args.get('page', 1, type=int)
    query = Patient.query
    if q:
        query = query.filter(
            db.or_(Patient.full_name.ilike(f'%{q}%'),
                   Patient.patient_id.ilike(f'%{q}%')))
    patients = query.order_by(Patient.created_at.desc()).paginate(page=page, per_page=15, error_out=False)
    return render_template('patients/list.html', patients=patients, q=q)

@patients_bp.route('/patients/new', methods=['GET','POST'])
def new_patient():
    if request.method == 'POST':
        p = Patient(
            patient_id   = _gen_pid(),
            full_name    = request.form['full_name'].strip(),
            age          = request.form.get('age', type=int),
            gender       = request.form.get('gender',''),
            eye          = request.form.get('eye',''),
            referring_dr = request.form.get('referring_dr','').strip(),
            hospital     = request.form.get('hospital','').strip(),
            notes        = request.form.get('notes','').strip(),
        )
        db.session.add(p)
        db.session.commit()
        flash(f'Patient {p.full_name} registered (ID: {p.patient_id})', 'success')
        return redirect(url_for('patients.patient_detail', pid=p.id))
    return render_template('patients/new.html')

@patients_bp.route('/patients/<int:pid>')
def patient_detail(pid):
    patient = Patient.query.get_or_404(pid)
    preds   = (patient.predictions
               .order_by(Prediction.created_at.desc()).all())
    return render_template('patients/detail.html', patient=patient, predictions=preds)

@patients_bp.route('/patients/<int:pid>/delete', methods=['POST'])
def delete_patient(pid):
    p = Patient.query.get_or_404(pid)
    db.session.delete(p)
    db.session.commit()
    flash(f'Patient {p.full_name} deleted.', 'info')
    return redirect(url_for('patients.list_patients'))

@patients_bp.route('/patients/search')
def search_patients():
    q = request.args.get('q','')
    results = Patient.query.filter(
        db.or_(Patient.full_name.ilike(f'%{q}%'),
               Patient.patient_id.ilike(f'%{q}%'))
    ).limit(10).all()
    return jsonify([{'id':p.id,'name':p.full_name,'pid':p.patient_id} for p in results])
