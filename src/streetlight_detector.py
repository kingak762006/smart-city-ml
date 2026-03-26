"""
Street Light Failure Detection System
Detects and classifies street light failures from sensor data.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .base_model import BaseModel


class StreetlightDetector(BaseModel):
    """Street light failure detection and classification."""
    
    FAILURE_TYPES = {
        0: "Operational",
        1: "Bulb Failure",
        2: "Electrical Fault",
        3: "Sensor Malfunction",
        4: "Physical Damage"
    }
    
    MAINTENANCE_PRIORITY = {
        0: "None",
        1: "Low - Schedule routine maintenance",
        2: "Medium - Repair within 48 hours",
        3: "High - Repair within 24 hours",
        4: "Critical - Immediate attention required"
    }
    
    def __init__(self, model_path='models'):
        super().__init__('streetlight_model', model_path)
        self.detection_model = None
        self.failure_type_model = None
    
    def _get_model(self):
        """Return Random Forest for failure detection."""
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    
    def _get_feature_columns(self):
        return [
            'voltage', 'current', 'power_consumption', 'operating_hours',
            'days_since_maintenance', 'ambient_light_level', 'temperature',
            'humidity', 'vibration_level', 'power_fluctuations',
            'age_years', 'light_type', 'weather_exposure'
        ]
    
    def _get_target_column(self):
        return 'is_failure'
    
    def train(self, df, test_size=0.2, handle_imbalance=True):
        """Train detection and failure type models."""
        # Detection model
        print("\n--- Training Failure Detection Model ---")
        self.target_column = 'is_failure'
        metrics_detection = super().train(df, test_size, handle_imbalance)
        self.detection_model = self.model
        
        # Failure type model
        print("\n--- Training Failure Type Model ---")
        failure_df = df[df['is_failure'] == 1].copy()
        self.target_column = 'failure_type'
        
        X, y = self.preprocess_data(failure_df, fit=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        self.failure_type_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42
        )
        self.failure_type_model.fit(X_train, y_train)
        
        metrics_type = self.evaluate(X_test, y_test)
        
        self.model = self.detection_model
        self.is_trained = True
        
        return {'detection': metrics_detection, 'failure_type': metrics_type}
    
    def save_model(self):
        """Save models to disk."""
        import joblib
        import os
        
        save_dict = {
            'detection_model': self.detection_model,
            'failure_type_model': self.failure_type_model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }
        
        model_file = os.path.join(self.model_path, f'{self.model_name}.pkl')
        joblib.dump(save_dict, model_file)
        print(f"Models saved to {model_file}")
    
    def load_model(self):
        """Load models from disk."""
        import joblib
        import os
        
        model_file = os.path.join(self.model_path, f'{self.model_name}.pkl')
        save_dict = joblib.load(model_file)
        
        self.detection_model = save_dict['detection_model']
        self.failure_type_model = save_dict['failure_type_model']
        self.model = self.detection_model
        self.scaler = save_dict['scaler']
        self.label_encoders = save_dict['label_encoders']
        self.feature_columns = save_dict['feature_columns']
        self.is_trained = True
        
        print(f"Models loaded from {model_file}")
    
    def detect_failure(self, input_data):
        """
        Detect street light failure and classify type.
        
        Returns:
            Tuple of (is_failure, failure_type, type_name, priority, confidence, details)
        """
        if not self.is_trained:
            self.load_model()
        
        import pandas as pd
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])
        
        X = input_data[self.feature_columns].copy()
        X_scaled = self.scaler.transform(X)
        
        # Detection
        is_failure = self.detection_model.predict(X_scaled)[0]
        detection_prob = self.detection_model.predict_proba(X_scaled)[0]
        
        # Analyze health metrics
        health_metrics = self._analyze_health(input_data.iloc[0])
        
        if is_failure == 0:
            return False, 0, "Operational", "None", detection_prob[0], {
                'failure_probability': detection_prob[1],
                'health_metrics': health_metrics,
                'preventive_maintenance': self._get_preventive_maintenance(input_data.iloc[0])
            }
        
        # Failure type classification
        failure_type = self.failure_type_model.predict(X_scaled)[0]
        type_prob = self.failure_type_model.predict_proba(X_scaled)[0]
        type_name = self.FAILURE_TYPES.get(failure_type, "Unknown")
        priority = self.MAINTENANCE_PRIORITY.get(failure_type, "Unknown")
        
        return True, failure_type, type_name, priority, type_prob[failure_type-1], {
            'detection_confidence': detection_prob[1],
            'type_probabilities': {
                self.FAILURE_TYPES[i+1]: prob 
                for i, prob in enumerate(type_prob)
            },
            'health_metrics': health_metrics,
            'repair_recommendations': self._get_repair_recommendations(failure_type, input_data.iloc[0])
        }
    
    def _analyze_health(self, data):
        """Analyze street light health metrics."""
        health = {}
        
        # Voltage health (should be 220-240V)
        voltage = data.get('voltage', 230)
        if 220 <= voltage <= 240:
            health['voltage'] = 'Normal'
        elif 200 <= voltage < 220 or 240 < voltage <= 250:
            health['voltage'] = 'Warning'
        else:
            health['voltage'] = 'Critical'
        
        # Age health
        age = data.get('age_years', 0)
        if age < 5:
            health['age'] = 'Good'
        elif age < 10:
            health['age'] = 'Moderate'
        else:
            health['age'] = 'End of Life'
        
        # Maintenance health
        days = data.get('days_since_maintenance', 0)
        if days < 90:
            health['maintenance'] = 'Current'
        elif days < 180:
            health['maintenance'] = 'Due Soon'
        else:
            health['maintenance'] = 'Overdue'
        
        return health
    
    def _get_preventive_maintenance(self, data):
        """Generate preventive maintenance recommendations."""
        recommendations = []
        
        if data.get('operating_hours', 0) > 40000:
            recommendations.append("Consider bulb replacement (high operating hours)")
        
        if data.get('days_since_maintenance', 0) > 180:
            recommendations.append("Schedule routine maintenance check")
        
        if data.get('age_years', 0) > 8:
            recommendations.append("Evaluate for fixture replacement")
        
        if data.get('power_fluctuations', 0) > 5:
            recommendations.append("Check electrical connections")
        
        return recommendations if recommendations else ["No immediate maintenance required"]
    
    def _get_repair_recommendations(self, failure_type, data):
        """Generate repair recommendations based on failure type."""
        recommendations = {
            1: [  # Bulb Failure
                "Replace bulb/LED module",
                "Check socket for corrosion",
                "Test after replacement"
            ],
            2: [  # Electrical Fault
                "Inspect wiring for damage",
                "Check ballast/driver",
                "Test voltage at connection points",
                "Replace faulty components"
            ],
            3: [  # Sensor Malfunction
                "Clean photocell sensor",
                "Test sensor response",
                "Replace sensor if necessary",
                "Check timer settings"
            ],
            4: [  # Physical Damage
                "Assess structural integrity",
                "Check for vandalism",
                "Replace damaged components",
                "Consider protective measures"
            ]
        }
        
        return recommendations.get(failure_type, ["Perform general inspection"])


def train_streetlight_model():
    """Train and save streetlight failure detection model."""
    detector = StreetlightDetector()
    df = detector.load_data('data/streetlight/streetlight_data.csv')
    metrics = detector.train(df)
    detector.save_model()
    
    # Test prediction
    test_input = {
        'voltage': 195,
        'current': 0.15,
        'power_consumption': 25,
        'operating_hours': 45000,
        'days_since_maintenance': 250,
        'ambient_light_level': 10,
        'temperature': 65,
        'humidity': 70,
        'vibration_level': 12,
        'power_fluctuations': 15,
        'age_years': 12,
        'light_type': 1,
        'weather_exposure': 0.8
    }
    
    is_failure, f_type, name, priority, conf, details = detector.detect_failure(test_input)
    print(f"\nTest: Failure={is_failure}, Type={name}, Priority={priority}, Confidence={conf:.2%}")
    
    return detector, metrics


if __name__ == "__main__":
    train_streetlight_model()
