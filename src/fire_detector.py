"""
Fire Detection System
Detects fires from sensor and image data with severity classification.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from .base_model import BaseModel


class FireDetector(BaseModel):
    """Fire detection and classification."""
    
    FIRE_TYPES = {
        0: "No Fire",
        1: "Small Fire",
        2: "Medium Fire",
        3: "Large Fire"
    }
    
    ALERT_LEVELS = {
        0: "Normal",
        1: "Warning - Monitor Closely",
        2: "Alert - Prepare Response",
        3: "Emergency - Immediate Action"
    }
    
    def __init__(self, model_path='models'):
        super().__init__('fire_model', model_path)
        self.detection_model = None
        self.type_model = None
    
    def _get_model(self):
        """Return Gradient Boosting for fire detection."""
        return GradientBoostingClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            min_samples_split=5,
            subsample=0.9,
            random_state=42
        )
    
    def _get_feature_columns(self):
        return [
            'temperature', 'humidity', 'smoke_density', 'co_level',
            'co2_level', 'flame_pixel_ratio', 'red_channel_mean',
            'orange_ratio', 'motion_intensity', 'heat_signature',
            'time_of_day', 'location_type'
        ]
    
    def _get_target_column(self):
        return 'is_fire'
    
    def train(self, df, test_size=0.2, handle_imbalance=True):
        """Train detection and fire type models."""
        # Detection model
        print("\n--- Training Fire Detection Model ---")
        self.target_column = 'is_fire'
        metrics_detection = super().train(df, test_size, handle_imbalance)
        self.detection_model = self.model
        
        # Fire type model
        print("\n--- Training Fire Type Model ---")
        fire_df = df[df['is_fire'] == 1].copy()
        self.target_column = 'fire_type'
        
        X, y = self.preprocess_data(fire_df, fit=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        self.type_model = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=6,
            random_state=42
        )
        self.type_model.fit(X_train, y_train)
        
        metrics_type = self.evaluate(X_test, y_test)
        
        self.model = self.detection_model
        self.is_trained = True
        
        return {'detection': metrics_detection, 'fire_type': metrics_type}
    
    def save_model(self):
        """Save both models."""
        import joblib
        import os
        
        save_dict = {
            'detection_model': self.detection_model,
            'type_model': self.type_model,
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
        self.type_model = save_dict['type_model']
        self.model = self.detection_model
        self.scaler = save_dict['scaler']
        self.label_encoders = save_dict['label_encoders']
        self.feature_columns = save_dict['feature_columns']
        self.is_trained = True
        
        print(f"Models loaded from {model_file}")
    
    def detect_fire(self, input_data):
        """
        Detect fire and classify type.
        
        Returns:
            Tuple of (is_fire, fire_type, type_name, alert_level, confidence, details)
        """
        if not self.is_trained:
            self.load_model()
        
        import pandas as pd
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])
        
        X = input_data[self.feature_columns].copy()
        X_scaled = self.scaler.transform(X)
        
        # Detection
        is_fire = self.detection_model.predict(X_scaled)[0]
        detection_prob = self.detection_model.predict_proba(X_scaled)[0]
        
        if is_fire == 0:
            return False, 0, "No Fire", "Normal", detection_prob[0], {
                'fire_probability': detection_prob[1],
                'risk_factors': self._analyze_risk_factors(input_data.iloc[0])
            }
        
        # Fire type classification
        fire_type = self.type_model.predict(X_scaled)[0]
        type_prob = self.type_model.predict_proba(X_scaled)[0]
        type_name = self.FIRE_TYPES.get(fire_type, "Unknown")
        alert_level = self.ALERT_LEVELS.get(fire_type, "Unknown")
        
        return True, fire_type, type_name, alert_level, type_prob[fire_type-1], {
            'detection_confidence': detection_prob[1],
            'type_probabilities': {
                self.FIRE_TYPES[i+1]: prob 
                for i, prob in enumerate(type_prob)
            },
            'emergency_response': self._get_emergency_response(fire_type, input_data.iloc[0])
        }
    
    def _analyze_risk_factors(self, data):
        """Analyze risk factors even when no fire is detected."""
        risks = []
        
        if data.get('smoke_density', 0) > 10:
            risks.append("Elevated smoke levels detected")
        if data.get('co_level', 0) > 15:
            risks.append("CO levels above normal")
        if data.get('temperature', 20) > 35:
            risks.append("High ambient temperature")
        if data.get('humidity', 50) < 30:
            risks.append("Low humidity - increased fire risk")
        
        return risks if risks else ["No significant risk factors"]
    
    def _get_emergency_response(self, fire_type, data):
        """Generate emergency response recommendations."""
        responses = []
        location_types = {0: "Residential", 1: "Commercial", 2: "Industrial", 3: "Forest"}
        location = location_types.get(data.get('location_type', 0), "Unknown")
        
        if fire_type >= 2:
            responses.append("Dispatch fire brigade immediately")
            responses.append("Evacuate area within 200m radius")
            responses.append("Alert nearby emergency services")
        
        if fire_type >= 3:
            responses.append("Request additional fire units")
            responses.append("Notify hospital for potential casualties")
            responses.append("Set up command center")
        
        if location == "Industrial":
            responses.append("Check for hazardous material containment")
        elif location == "Forest":
            responses.append("Deploy aerial surveillance")
            responses.append("Prepare firebreak teams")
        
        if not responses:
            responses.append("Monitor situation closely")
            responses.append("Prepare fire extinguishment equipment")
        
        return responses


def train_fire_model():
    """Train and save fire detection model."""
    detector = FireDetector()
    df = detector.load_data('data/fire/fire_data.csv')
    metrics = detector.train(df)
    detector.save_model()
    
    # Test prediction
    test_input = {
        'temperature': 50,
        'humidity': 20,
        'smoke_density': 80,
        'co_level': 150,
        'co2_level': 2500,
        'flame_pixel_ratio': 0.25,
        'red_channel_mean': 190,
        'orange_ratio': 0.35,
        'motion_intensity': 45,
        'heat_signature': 180,
        'time_of_day': 14,
        'location_type': 1
    }
    
    is_fire, f_type, name, alert, conf, details = detector.detect_fire(test_input)
    print(f"\nTest: Fire={is_fire}, Type={name}, Alert={alert}, Confidence={conf:.2%}")
    
    return detector, metrics


if __name__ == "__main__":
    train_fire_model()
