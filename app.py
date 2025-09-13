# app.py
from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from inference import infer_image
import os
import uuid

# --- Flask setup ---
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['UPLOAD_FOLDER'] = 'uploads'
db = SQLAlchemy(app)

# Ensure uploads folder exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# --- User model ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    credits = db.Column(db.Integer, default=0)

with app.app_context():
    db.create_all()

# --- Analyze route ---
@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        username = request.form['username']
        description = request.form['description']
        file = request.files['image']

        # Save uploaded image
        filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Get or create user
        user = User.query.filter_by(username=username).first()
        if not user:
            user = User(username=username, credits=0)
            db.session.add(user)
            db.session.commit()

        # Run inference
        result = infer_image(filepath, description)

        # Update user credits if awarded
        if result.get('credits_awarded', 0) > 0:
            user.credits += result['credits_awarded']
            db.session.commit()

        # Response
        response = {
            "status": result.get('status', 'error'),
            "reason": result.get('reason', ''),
            "credits_awarded": result.get('credits_awarded', 0),
            "description_match": result.get('description_match'),
            "total_credits": user.credits
        }
        return jsonify(response)

    except Exception as e:
        print(f"[ERROR] Exception in /analyze: {e}")
        return jsonify({"status": "error", "reason": str(e)}), 500

# --- Leaderboard route ---
@app.route('/leaderboard', methods=['GET'])
def leaderboard():
    users = User.query.order_by(User.credits.desc()).all()
    data = [{"username": u.username, "credits": u.credits} for u in users]
    return jsonify({"leaderboard": data})

# --- Run Flask app ---
if __name__ == '__main__':
    app.run(debug=True)
