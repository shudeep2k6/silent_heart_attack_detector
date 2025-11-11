import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
try:
    import tensorflow as tf
    from tensorflow import keras

    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    print("TensorFlow not found. Using Random Forest only.")


class HeartAttackPredictor:
    def __init__(self):
        self.rf_model = None
        self.nn_model = None
        self.scaler = StandardScaler()
        self.feature_names = [
            'heart_rate', 'oxygen_level', 'sleep_hours', 'resting_heart_rate',
            'age', 'systolic_bp', 'diastolic_bp', 'steps', 'stress_level', 'bmi'
        ]
        self.model_accuracy = None

    def generate_synthetic_data(self, n_samples=1000):
        """Generate synthetic training data"""
        np.random.seed(42)

        data = []
        for _ in range(n_samples):
            age = np.random.randint(30, 80)
            age_factor = (age - 30) / 50

            if np.random.random() < 0.3:
                heart_rate = np.random.normal(85 + age_factor * 15, 10)
                oxygen_level = np.random.normal(94 - age_factor * 2, 2)
                sleep_hours = np.random.normal(5 - age_factor, 1)
                resting_hr = np.random.normal(75 + age_factor * 10, 8)
                systolic_bp = np.random.normal(145 + age_factor * 10, 15)
                diastolic_bp = np.random.normal(90 + age_factor * 5, 10)
                steps = np.random.normal(3000 - age_factor * 500, 800)
                stress_level = np.random.normal(7 + age_factor * 2, 1)
                bmi = np.random.normal(28 + age_factor * 3, 3)
                risk = 1
            else:
                heart_rate = np.random.normal(70, 8)
                oxygen_level = np.random.normal(98, 1)
                sleep_hours = np.random.normal(7.5, 0.8)
                resting_hr = np.random.normal(62, 6)
                systolic_bp = np.random.normal(115, 10)
                diastolic_bp = np.random.normal(75, 8)
                steps = np.random.normal(8000, 1500)
                stress_level = np.random.normal(4, 1.5)
                bmi = np.random.normal(23, 2)
                risk = 0

            data.append([
                max(40, min(150, heart_rate)),
                max(85, min(100, oxygen_level)),
                max(3, min(12, sleep_hours)),
                max(45, min(100, resting_hr)),
                age,
                max(90, min(200, systolic_bp)),
                max(60, min(130, diastolic_bp)),
                max(0, steps),
                max(1, min(10, stress_level)),
                max(15, min(45, bmi)),
                risk
            ])

        df = pd.DataFrame(data, columns=self.feature_names + ['risk'])

        # 🔽 Add this line to save the dataset as CSV
        df.to_csv("synthetic_heart_data.csv", index=False)

        print("✅ Synthetic dataset saved as 'synthetic_heart_data.csv'")

        return df

    def train_model(self):
        """Train models"""
        print("Generating training data...")
        df = self.generate_synthetic_data(2000)

        X = df[self.feature_names].values
        y = df['risk'].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print("Training Random Forest...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
        self.rf_model.fit(X_train_scaled, y_train)

        if HAS_TENSORFLOW:
            print("Training Neural Network...")
            self.nn_model = keras.Sequential([
                keras.layers.Dense(64, activation='relu', input_shape=(10,)),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(32, activation='relu'),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(16, activation='relu'),
                keras.layers.Dense(1, activation='sigmoid')
            ])

            self.nn_model.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
            )

            self.nn_model.fit(
                X_train_scaled, y_train,
                epochs=50,
                batch_size=32,
                validation_split=0.2,
                verbose=0
            )

        rf_pred = self.rf_model.predict(X_test_scaled)

        if HAS_TENSORFLOW and self.nn_model:
            nn_pred = (self.nn_model.predict(X_test_scaled, verbose=0) > 0.5).astype(int).flatten()
            ensemble_pred = ((rf_pred + nn_pred) / 2) > 0.5
        else:
            ensemble_pred = rf_pred

        accuracy = accuracy_score(y_test, ensemble_pred)
        self.model_accuracy = accuracy

        print(f"\nModel Accuracy: {accuracy:.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, ensemble_pred))

        self.save_model()
        return accuracy

    def predict(self, features_dict):
        """Make prediction"""
        features = np.array([[
            features_dict['heart_rate'],
            features_dict['oxygen_level'],
            features_dict['sleep_hours'],
            features_dict['resting_heart_rate'],
            features_dict['age'],
            features_dict['systolic_bp'],
            features_dict['diastolic_bp'],
            features_dict['steps'],
            features_dict['stress_level'],
            features_dict['bmi']
        ]])

        features_scaled = self.scaler.transform(features)

        rf_prob = self.rf_model.predict_proba(features_scaled)[0][1]

        if HAS_TENSORFLOW and self.nn_model:
            nn_prob = self.nn_model.predict(features_scaled, verbose=0)[0][0]
            risk_probability = (rf_prob + nn_prob) / 2
        else:
            risk_probability = rf_prob
            nn_prob = rf_prob

        if risk_probability > 0.7:
            risk_level = 'High'
            risk_color = 'red'
        elif risk_probability > 0.4:
            risk_level = 'Medium'
            risk_color = 'yellow'
        else:
            risk_level = 'Low'
            risk_color = 'green'

        risk_factors = self._analyze_risk_factors(features_dict)

        feature_importance = dict(zip(
            self.feature_names,
            self.rf_model.feature_importances_
        ))

        return {
            'risk_probability': float(risk_probability),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_factors': risk_factors,
            'feature_importance': feature_importance,
            'rf_probability': float(rf_prob),
            'nn_probability': float(nn_prob)
        }

    def _analyze_risk_factors(self, features):
        """Analyze risk factors"""
        factors = []

        if features['heart_rate'] > 80:
            factors.append({
                'factor': 'Elevated heart rate',
                'value': features['heart_rate'],
                'threshold': 80,
                'severity': 'moderate'
            })

        if features['oxygen_level'] < 95:
            factors.append({
                'factor': 'Low oxygen saturation',
                'value': features['oxygen_level'],
                'threshold': 95,
                'severity': 'high'
            })

        if features['sleep_hours'] < 6:
            factors.append({
                'factor': 'Insufficient sleep',
                'value': features['sleep_hours'],
                'threshold': 6,
                'severity': 'moderate'
            })

        if features['resting_heart_rate'] > 75:
            factors.append({
                'factor': 'High resting heart rate',
                'value': features['resting_heart_rate'],
                'threshold': 75,
                'severity': 'moderate'
            })

        if features['age'] > 55:
            factors.append({
                'factor': 'Age risk factor',
                'value': features['age'],
                'threshold': 55,
                'severity': 'low'
            })

        if features['systolic_bp'] > 140:
            factors.append({
                'factor': 'High blood pressure (systolic)',
                'value': features['systolic_bp'],
                'threshold': 140,
                'severity': 'high'
            })

        if features['diastolic_bp'] > 90:
            factors.append({
                'factor': 'High blood pressure (diastolic)',
                'value': features['diastolic_bp'],
                'threshold': 90,
                'severity': 'high'
            })

        if features['steps'] < 3000:
            factors.append({
                'factor': 'Low physical activity',
                'value': features['steps'],
                'threshold': 3000,
                'severity': 'moderate'
            })

        if features['stress_level'] > 7:
            factors.append({
                'factor': 'High stress level',
                'value': features['stress_level'],
                'threshold': 7,
                'severity': 'moderate'
            })

        if features['bmi'] > 30:
            factors.append({
                'factor': 'Obesity (high BMI)',
                'value': features['bmi'],
                'threshold': 30,
                'severity': 'high'
            })

        return factors

    def save_model(self):
        """Save models"""
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.rf_model, 'models/rf_model.pkl')
        joblib.dump(self.scaler, 'models/scaler.pkl')
        if HAS_TENSORFLOW and self.nn_model:
            self.nn_model.save('models/nn_model.h5')
        print("Models saved successfully!")

    def load_model(self):
        """Load models"""
        self.rf_model = joblib.load('models/rf_model.pkl')
        self.scaler = joblib.load('models/scaler.pkl')
        if HAS_TENSORFLOW and os.path.exists('models/nn_model.h5'):
            self.nn_model = keras.models.load_model('models/nn_model.h5')
        print("Models loaded successfully!")

    def get_model_accuracy(self):
        return self.model_accuracy