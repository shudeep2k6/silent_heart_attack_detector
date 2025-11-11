from flask import Flask, request, jsonify
from flask_cors import CORS
from datetime import datetime
import os

app = Flask(__name__)
CORS(app)

from ml_model import HeartAttackPredictor
from google_fit_integration import GoogleFitClient

predictor = HeartAttackPredictor()
google_fit_client = GoogleFitClient()


@app.route('/')
def index():
    """Serve the main HTML page"""
    return '''
    <!DOCTYPE REDIRECT>
    <html>
    <head>
        <meta http-equiv="refresh" content="0; url=http://localhost:5000/index.html">
    </head>
    <body>
        <p>Redirecting to application...</p>
        <p>If not redirected, open: <a href="index.html">index.html</a></p>
    </body>
    </html>
    '''


@app.route('/index.html')
def serve_frontend():
    """Serve the frontend HTML file"""
    try:
        with open('index.html', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return '''
        <h1>⚠️ index.html not found</h1>
        <p>Please create an index.html file in the same directory as app.py</p>
        <p>Or open the index.html file directly in your browser</p>
        ''', 404


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor.rf_model is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/train', methods=['POST'])
def train_model():
    try:
        accuracy = predictor.train_model()
        return jsonify({
            'status': 'success',
            'message': 'Model trained successfully',
            'accuracy': accuracy
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        features = {
            'heart_rate': data.get('heartRate', 75),
            'oxygen_level': data.get('oxygenLevel', 98),
            'sleep_hours': data.get('sleepHours', 7),
            'resting_heart_rate': data.get('restingHeartRate', 65),
            'age': data.get('age', 45),
            'systolic_bp': data.get('systolicBP', 120),
            'diastolic_bp': data.get('diastolicBP', 80),
            'steps': data.get('steps', 5000),
            'stress_level': data.get('stressLevel', 5),
            'bmi': data.get('bmi', 25)
        }

        result = predictor.predict(features)

        return jsonify({
            'status': 'success',
            'prediction': result
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/google-fit/auth-url', methods=['GET'])
def get_auth_url():
    try:
        auth_url = google_fit_client.get_authorization_url()
        return jsonify({
            'status': 'success',
            'auth_url': auth_url
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/google-fit/callback', methods=['POST'])
def google_fit_callback():
    try:
        code = request.json.get('code')
        google_fit_client.get_credentials_from_code(code)

        return jsonify({
            'status': 'success',
            'message': 'Successfully authenticated'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/google-fit/data', methods=['GET'])
def get_google_fit_data():
    try:
        days = request.args.get('days', 7, type=int)
        data = google_fit_client.get_health_data(days)

        return jsonify({
            'status': 'success',
            'data': data
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


if __name__ == '__main__':
    if not os.path.exists('models/rf_model.pkl'):
        print("Training model on startup...")
        predictor.train_model()
    else:
        print("Loading existing model...")
        predictor.load_model()

    print("\n" + "=" * 50)
    print("🚀 Heart Attack Predictor API Server")
    print("=" * 50)
    print("📡 Server running at: http://localhost:5000")
    print("📋 Endpoints:")
    print("   GET  /api/health - Health check")
    print("   POST /api/train - Train model")
    print("   POST /api/predict - Make prediction")
    print("=" * 50 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)

