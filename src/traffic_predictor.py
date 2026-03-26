"""
Traffic Management Predictor
Predicts traffic congestion levels using sensor and environmental data.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from .base_model import BaseModel


class TrafficPredictor(BaseModel):
    """Traffic congestion level predictor."""
    
    CONGESTION_LEVELS = {
        0: "Free Flow",
        1: "Light Traffic",
        2: "Moderate Traffic",
        3: "Heavy Traffic",
        4: "Severe Congestion"
    }
    
    def __init__(self, model_path='models'):
        super().__init__('traffic_model', model_path)
    
    def _get_model(self):
        """Return Gradient Boosting classifier optimized for traffic prediction."""
        return GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            min_samples_split=10,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42
        )
    
    def _get_feature_columns(self):
        return [
            'hour', 'day_of_week', 'month', 'is_holiday',
            'weather_condition', 'temperature', 'num_vehicles_upstream',
            'avg_speed_upstream', 'incident_nearby', 'road_type',
            'num_lanes', 'traffic_signal_timing'
        ]
    
    def _get_target_column(self):
        return 'congestion_level'
    
    def predict_congestion(self, input_data):
        """
        Predict traffic congestion level.
        
        Args:
            input_data: Dictionary with traffic features
            
        Returns:
            Tuple of (congestion_level, level_name, confidence, all_probabilities)
        """
        prediction, probabilities = self.predict(input_data)
        level_name = self.CONGESTION_LEVELS.get(prediction, "Unknown")
        confidence = probabilities[prediction]
        
        return prediction, level_name, confidence, probabilities
    
    def get_recommendations(self, congestion_level, input_data):
        """Generate traffic management recommendations."""
        recommendations = []
        
        if congestion_level >= 3:
            recommendations.append("Consider rerouting traffic to alternative roads")
            recommendations.append("Extend green light duration on main corridor")
            
            if input_data.get('incident_nearby', 0) == 1:
                recommendations.append("Dispatch incident response team")
                recommendations.append("Activate dynamic message signs for incident alert")
        
        if congestion_level >= 2:
            recommendations.append("Activate adaptive signal timing")
            recommendations.append("Monitor upstream intersections closely")
        
        if input_data.get('weather_condition', 0) > 0:
            recommendations.append("Reduce speed limits due to weather conditions")
            recommendations.append("Increase signal timing buffer for safety")
        
        if not recommendations:
            recommendations.append("Traffic flowing normally. No action required.")
        
        return recommendations


def train_traffic_model():
    """Train and save traffic prediction model."""
    predictor = TrafficPredictor()
    df = predictor.load_data('data/traffic/traffic_data.csv')
    metrics = predictor.train(df)
    predictor.save_model()
    
    # Test prediction
    test_input = {
        'hour': 8,
        'day_of_week': 1,
        'month': 6,
        'is_holiday': 0,
        'weather_condition': 0,
        'temperature': 22,
        'num_vehicles_upstream': 65,
        'avg_speed_upstream': 45,
        'incident_nearby': 0,
        'road_type': 1,
        'num_lanes': 3,
        'traffic_signal_timing': 60
    }
    
    level, name, confidence, probs = predictor.predict_congestion(test_input)
    print(f"\nTest Prediction: {name} (Level {level}) - Confidence: {confidence:.2%}")
    print(f"Recommendations: {predictor.get_recommendations(level, test_input)}")
    
    return predictor, metrics


if __name__ == "__main__":
    train_traffic_model()
