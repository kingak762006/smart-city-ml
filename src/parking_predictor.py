"""
Parking Availability Prediction System
Predicts free parking spaces and availability classification.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from .base_model import BaseModel


class ParkingPredictor(BaseModel):
    """Parking availability prediction."""
    
    AVAILABILITY_CLASSES = {
        0: "Full",
        1: "Limited (< 10 spots)",
        2: "Available",
        3: "Plenty Available"
    }
    
    def __init__(self, model_path='models'):
        super().__init__('parking_model', model_path)
        self.classifier = None
        self.regressor = None
    
    def _get_model(self):
        """Return classifier for availability classification."""
        return GradientBoostingClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            min_samples_split=10,
            subsample=0.8,
            random_state=42
        )
    
    def _get_feature_columns(self):
        return [
            'hour', 'day_of_week', 'month', 'is_holiday',
            'is_event_nearby', 'weather_condition', 'temperature',
            'parking_lot_capacity', 'lot_type', 'distance_to_center',
            'nearby_poi_count', 'public_transit_access', 'hourly_rate',
            'previous_hour_occupancy'
        ]
    
    def _get_target_column(self):
        return 'availability_class'
    
    def train(self, df, test_size=0.2, handle_imbalance=True):
        """Train classification and regression models."""
        # Classification model
        print("\n--- Training Availability Classification Model ---")
        self.target_column = 'availability_class'
        metrics_class = super().train(df, test_size, handle_imbalance)
        self.classifier = self.model
        
        # Regression model for exact space prediction
        print("\n--- Training Free Space Regression Model ---")
        X, _ = self.preprocess_data(df, fit=False)
        y_reg = df['free_spaces'].values
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_reg, test_size=test_size, random_state=42
        )
        
        self.regressor = GradientBoostingRegressor(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        self.regressor.fit(X_train, y_train)
        
        # Evaluate regressor
        from sklearn.metrics import mean_absolute_error, r2_score
        y_pred = self.regressor.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nRegression Metrics:")
        print(f"MAE: {mae:.2f} spaces")
        print(f"R² Score: {r2:.4f}")
        
        self.model = self.classifier
        self.is_trained = True
        
        return {
            'classification': metrics_class,
            'regression': {'mae': mae, 'r2': r2}
        }
    
    def save_model(self):
        """Save both models."""
        import joblib
        import os
        
        save_dict = {
            'classifier': self.classifier,
            'regressor': self.regressor,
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
        
        self.classifier = save_dict['classifier']
        self.regressor = save_dict['regressor']
        self.model = self.classifier
        self.scaler = save_dict['scaler']
        self.label_encoders = save_dict['label_encoders']
        self.feature_columns = save_dict['feature_columns']
        self.is_trained = True
        
        print(f"Models loaded from {model_file}")
    
    def predict_parking(self, input_data):
        """
        Predict parking availability.
        
        Returns:
            Tuple of (availability_class, class_name, predicted_free_spaces, confidence, details)
        """
        if not self.is_trained:
            self.load_model()
        
        import pandas as pd
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])
        
        X = input_data[self.feature_columns].copy()
        X_scaled = self.scaler.transform(X)
        
        # Classification
        avail_class = self.classifier.predict(X_scaled)[0]
        class_prob = self.classifier.predict_proba(X_scaled)[0]
        class_name = self.AVAILABILITY_CLASSES.get(avail_class, "Unknown")
        
        # Regression
        free_spaces = max(0, int(round(self.regressor.predict(X_scaled)[0])))
        
        # Calculate occupancy rate
        capacity = input_data['parking_lot_capacity'].values[0]
        occupancy_rate = 1 - (free_spaces / capacity) if capacity > 0 else 1
        
        return avail_class, class_name, free_spaces, class_prob[avail_class], {
            'class_probabilities': {
                self.AVAILABILITY_CLASSES[i]: prob 
                for i, prob in enumerate(class_prob)
            },
            'estimated_occupancy_rate': f"{occupancy_rate:.1%}",
            'parking_lot_capacity': capacity,
            'recommendation': self._get_recommendation(avail_class, free_spaces, input_data.iloc[0])
        }
    
    def find_best_parking(self, locations_data):
        """
        Find best parking location from multiple options.
        
        Args:
            locations_data: List of dictionaries with parking lot data
            
        Returns:
            Sorted list of parking options with predictions
        """
        results = []
        
        for i, location in enumerate(locations_data):
            avail_class, class_name, free_spaces, conf, details = self.predict_parking(location)
            
            # Calculate score (higher is better)
            availability_score = (3 - avail_class) * 25  # 0-75
            distance_score = max(0, 25 - location.get('distance_to_center', 5) * 2)  # 0-25
            price_score = max(0, 10 - location.get('hourly_rate', 5))  # 0-10
            
            total_score = availability_score + distance_score + price_score
            
            results.append({
                'location_id': i,
                'availability': class_name,
                'free_spaces': free_spaces,
                'confidence': conf,
                'score': total_score,
                'details': details
            })
        
        # Sort by score (descending)
        results.sort(key=lambda x: x['score'], reverse=True)
        
        return results
    
    def _get_recommendation(self, avail_class, free_spaces, data):
        """Generate parking recommendation."""
        if avail_class == 0:
            return "Parking lot is full. Consider alternative locations or timing."
        elif avail_class == 1:
            return f"Limited parking available ({free_spaces} spots). Arrive soon or have backup."
        elif avail_class == 2:
            return f"Good availability ({free_spaces} spots). Should find parking easily."
        else:
            return f"Plenty of parking available ({free_spaces} spots). No concerns."
    
    def predict_future_availability(self, base_data, hours_ahead=3):
        """
        Predict availability for the next few hours.
        
        Args:
            base_data: Current parking lot data
            hours_ahead: Number of hours to predict
            
        Returns:
            List of predictions for each hour
        """
        predictions = []
        
        for h in range(1, hours_ahead + 1):
            future_data = base_data.copy()
            future_hour = (base_data['hour'] + h) % 24
            future_data['hour'] = future_hour
            
            # Adjust previous_hour_occupancy based on trend
            if 7 <= future_hour <= 9 or 17 <= future_hour <= 19:
                future_data['previous_hour_occupancy'] = min(
                    0.95, base_data.get('previous_hour_occupancy', 0.5) + 0.1 * h
                )
            else:
                future_data['previous_hour_occupancy'] = max(
                    0.1, base_data.get('previous_hour_occupancy', 0.5) - 0.05 * h
                )
            
            avail_class, class_name, free_spaces, conf, _ = self.predict_parking(future_data)
            
            predictions.append({
                'hours_ahead': h,
                'hour': future_hour,
                'availability': class_name,
                'free_spaces': free_spaces,
                'confidence': conf
            })
        
        return predictions


def train_parking_model():
    """Train and save parking prediction model."""
    predictor = ParkingPredictor()
    df = predictor.load_data('data/parking/parking_data.csv')
    metrics = predictor.train(df)
    predictor.save_model()
    
    # Test prediction
    test_input = {
        'hour': 10,
        'day_of_week': 2,
        'month': 7,
        'is_holiday': 0,
        'is_event_nearby': 0,
        'weather_condition': 0,
        'temperature': 25,
        'parking_lot_capacity': 100,
        'lot_type': 2,
        'distance_to_center': 1.5,
        'nearby_poi_count': 8,
        'public_transit_access': 0.7,
        'hourly_rate': 3,
        'previous_hour_occupancy': 0.6
    }
    
    avail_class, name, spaces, conf, details = predictor.predict_parking(test_input)
    print(f"\nTest: {name}, Free Spaces={spaces}, Confidence={conf:.2%}")
    print(f"Recommendation: {details['recommendation']}")
    
    # Future prediction
    print("\nFuture Availability:")
    future = predictor.predict_future_availability(test_input, hours_ahead=3)
    for f in future:
        print(f"  +{f['hours_ahead']}h ({f['hour']:02d}:00): {f['availability']} ({f['free_spaces']} spots)")
    
    return predictor, metrics


if __name__ == "__main__":
    train_parking_model()
