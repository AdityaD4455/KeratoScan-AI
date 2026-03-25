from datetime import datetime
from app import db

class Patient(db.Model):
    __tablename__ = 'patients'
    id            = db.Column(db.Integer, primary_key=True)
    patient_id    = db.Column(db.String(20), unique=True, nullable=False)
    full_name     = db.Column(db.String(120), nullable=False)
    age           = db.Column(db.Integer)
    gender        = db.Column(db.String(10))
    eye           = db.Column(db.String(5))          # OD / OS
    referring_dr  = db.Column(db.String(120))
    hospital      = db.Column(db.String(200))
    notes         = db.Column(db.Text)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    predictions   = db.relationship('Prediction', backref='patient',
                                    lazy='dynamic', cascade='all,delete-orphan')

    def to_dict(self):
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class Prediction(db.Model):
    __tablename__ = 'predictions'
    id              = db.Column(db.Integer, primary_key=True)
    patient_id      = db.Column(db.Integer, db.ForeignKey('patients.id'), nullable=False)
    method          = db.Column(db.String(20))   # 'values' or 'image'
    model_used      = db.Column(db.String(50))
    predicted_class = db.Column(db.String(30))
    confidence      = db.Column(db.Float)
    risk_level      = db.Column(db.String(20))
    prob_normal     = db.Column(db.Float)
    prob_subclinical= db.Column(db.Float)
    prob_earlyKC    = db.Column(db.Float)
    prob_advancedKC = db.Column(db.Float)
    # Input data (JSON)
    input_values    = db.Column(db.Text)   # JSON of feature values
    image_filename  = db.Column(db.String(255))
    # Report
    report_path     = db.Column(db.String(255))
    created_at      = db.Column(db.DateTime, default=datetime.utcnow)

    def proba_dict(self):
        return {
            'Normal':      self.prob_normal or 0,
            'Subclinical': self.prob_subclinical or 0,
            'EarlyKC':     self.prob_earlyKC or 0,
            'AdvancedKC':  self.prob_advancedKC or 0,
        }

    def to_dict(self):
        d = {c.name: getattr(self, c.name) for c in self.__table__.columns}
        d['probabilities'] = self.proba_dict()
        return d
