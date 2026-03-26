"""
Pothole Detection System
Detects potholes from extracted image features and classifies severity.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .base_model import BaseModel


class PotholeDetector(BaseModel):
    """Pothole detection and severity classification."""
    
    SEVERITY_LEVELS = {
        0: "No Pothole",
        1: "Minor Pothole",
        2: "Moderate Pothole",
        3: "Severe Pothole"
    }
    
    def __init__(self, model_path='models'):
        super().__init__('pothole_model', model_path)
        self.detection_model = None
        self.severity_model = None
    
    def _get_model(self):
        """Return Random Forest for pothole detection."""
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
    
    def _get_feature_columns(self):
        return [
            'mean_intensity', 'std_intensity', 'edge_density',
            'dark_pixel_ratio', 'texture_contrast', 'texture_homogeneity',
            'circularity', 'aspect_ratio', 'area_ratio', 'depth_estimate',
            'road_surface_type', 'weather_visibility'
        ]
    
    def _get_target_column(self):
        return 'is_pothole'
    
    def train(self, df, test_size=0.2, handle_imbalance=True):
        """Train both detection and severity models."""
        # Train detection model
        print("\n--- Training Detection Model ---")
        self.target_column = 'is_pothole'
        metrics_detection = super().train(df, test_size, handle_imbalance)
        self.detection_model = self.model
        
        # Train severity model on pothole samples only
        print("\n--- Training Severity Model ---")
        pothole_df = df[df['is_pothole'] == 1].copy()
        self.target_column = 'severity'
        
        X, y = self.preprocess_data(pothole_df, fit=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        self.severity_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42
        )
        self.severity_model.fit(X_train, y_train)
        
        metrics_severity = self.evaluate(X_test, y_test)
        
        self.model = self.detection_model
        self.is_trained = True
        
        return {'detection': metrics_detection, 'severity': metrics_severity}
    
    def save_model(self):
        """Save both models."""
        import joblib
        import os
        
        save_dict = {
            'detection_model': self.detection_model,
            'severity_model': self.severity_model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }
        
        model_file = os.path.join(self.model_path, f'{self.model_name}.pkl')
        joblib.dump(save_dict, model_file)
        print(f"Models saved to {model_file}")
    
    def load_model(self):
        """Load both models."""
        import joblib
        import os
        
        model_file = os.path.join(self.model_path, f'{self.model_name}.pkl')
        save_dict = joblib.load(model_file)
        
        self.detection_model = save_dict['detection_model']
        self.severity_model = save_dict['severity_model']
        self.model = self.detection_model
        self.scaler = save_dict['scaler']
        self.label_encoders = save_dict['label_encoders']
        self.feature_columns = save_dict['feature_columns']
        self.is_trained = True
        
        print(f"Models loaded from {model_file}")
    
    def detect_pothole(self, input_data):
        """
        Detect pothole and classify severity.
        
        Returns:
            Tuple of (is_pothole, severity_level, severity_name, confidence, details)
        """
        if not self.is_trained:
            self.load_model()
        
        import pandas as pd
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])
        
        X = input_data[self.feature_columns].copy()
        X_scaled = self.scaler.transform(X)
        
        # Detection
        is_pothole = self.detection_model.predict(X_scaled)[0]
        detection_prob = self.detection_model.predict_proba(X_scaled)[0]
        
        if is_pothole == 0:
            return False, 0, "No Pothole", detection_prob[0], {
                'detection_confidence': detection_prob[0],
                'pothole_probability': detection_prob[1]
            }
        
        # Severity classification
        severity = self.severity_model.predict(X_scaled)[0]
        severity_prob = self.severity_model.predict_proba(X_scaled)[0]
        severity_name = self.SEVERITY_LEVELS.get(severity, "Unknown")
        
        return True, severity, severity_name, severity_prob[severity-1], {
            'detection_confidence': detection_prob[1],
            'severity_probabilities': {
                self.SEVERITY_LEVELS[i+1]: prob 
                for i, prob in enumerate(severity_prob)
            }
        }
    
    def get_repair_priority(self, severity, location_risk_factor=1.0):
        """Calculate repair priority score."""
        base_scores = {0: 0, 1: 25, 2: 50, 3: 90}
        priority_score = base_scores.get(severity, 0) * location_risk_factor
        
        if priority_score >= 80:
            return "Critical - Immediate Repair"
        elif priority_score >= 50:
            return "High - Schedule Within 1 Week"
        elif priority_score >= 25:
            return "Medium - Schedule Within 1 Month"
        else:
            return "Low - Monitor"


def train_pothole_model():
    """Train and save pothole detection model."""
    detector = PotholeDetector()
    df = detector.load_data('data/pothole/pothole_data.csv')
    metrics = detector.train(df)
    detector.save_model()
    
    # Test prediction
    test_input = {
        'mean_intensity': 55,
        'std_intensity': 40,
        'edge_density': 0.28,
        'dark_pixel_ratio': 0.5,
        'texture_contrast': 160,
        'texture_homogeneity': 0.25,
        'circularity': 0.65,
        'aspect_ratio': 1.1,
        'area_ratio': 0.55,
        'depth_estimate': 5.0,
        'road_surface_type': 0,
        'weather_visibility': 0.85
    }
    
    is_pothole, severity, name, conf, details = detector.detect_pothole(test_input)
    print(f"\nTest: Pothole={is_pothole}, Severity={name}, Confidence={conf:.2%}")
    print(f"Repair Priority: {detector.get_repair_priority(severity)}")
    
    return detector, metrics


if __name__ == "__main__":
    train_pothole_model()
