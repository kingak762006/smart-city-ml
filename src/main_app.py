"""
Smart City ML System - Main Application
Integrates all models and speech interface.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import DataGenerator
from src.traffic_predictor import TrafficPredictor
from src.pothole_detector import PotholeDetector
from src.fire_detector import FireDetector
from src.streetlight_detector import StreetlightDetector
from src.parking_predictor import ParkingPredictor
from src.speech_interface import SpeechInterface


class SmartCitySystem:
    """Main system integrating all smart city ML models."""
    
    def __init__(self, model_path='models', data_path='data'):
        self.model_path = model_path
        self.data_path = data_path
        
        # Initialize models
        self.traffic_model = TrafficPredictor(model_path)
        self.pothole_model = PotholeDetector(model_path)
        self.fire_model = FireDetector(model_path)
        self.streetlight_model = StreetlightDetector(model_path)
        self.parking_model = ParkingPredictor(model_path)
        
        # Initialize speech interface
        self.speech = SpeechInterface()
        
        # Track training status
        self.models_trained = False
    
    def generate_data(self):
        """Generate all training datasets."""
        print("\n" + "="*60)
        print("GENERATING TRAINING DATA")
        print("="*60)
        
        generator = DataGenerator(self.data_path)
        generator.generate_all_datasets()
    
    def train_all_models(self):
        """Train all ML models."""
        print("\n" + "="*60)
        print("TRAINING ALL MODELS")
        print("="*60)
        
        all_metrics = {}
        
        # Traffic Model
        try:
            df = self.traffic_model.load_data(f'{self.data_path}/traffic/traffic_data.csv')
            all_metrics['traffic'] = self.traffic_model.train(df)
            self.traffic_model.save_model()
        except Exception as e:
            print(f"Error training traffic model: {e}")
        
        # Pothole Model
        try:
            df = self.pothole_model.load_data(f'{self.data_path}/pothole/pothole_data.csv')
            all_metrics['pothole'] = self.pothole_model.train(df)
            self.pothole_model.save_model()
        except Exception as e:
            print(f"Error training pothole model: {e}")
        
        # Fire Model
        try:
            df = self.fire_model.load_data(f'{self.data_path}/fire/fire_data.csv')
            all_metrics['fire'] = self.fire_model.train(df)
            self.fire_model.save_model()
        except Exception as e:
            print(f"Error training fire model: {e}")
        
        # Streetlight Model
        try:
            df = self.streetlight_model.load_data(f'{self.data_path}/streetlight/streetlight_data.csv')
            all_metrics['streetlight'] = self.streetlight_model.train(df)
            self.streetlight_model.save_model()
        except Exception as e:
            print(f"Error training streetlight model: {e}")
        
        # Parking Model
        try:
            df = self.parking_model.load_data(f'{self.data_path}/parking/parking_data.csv')
            all_metrics['parking'] = self.parking_model.train(df)
            self.parking_model.save_model()
        except Exception as e:
            print(f"Error training parking model: {e}")
        
        self.models_trained = True
        
        # Print summary
        self._print_training_summary(all_metrics)
        
        return all_metrics
    
    def _print_training_summary(self, metrics):
        """Print summary of all model training."""
        print("\n" + "="*60)
        print("TRAINING SUMMARY")
        print("="*60)
        
        for model_name, model_metrics in metrics.items():
            print(f"\n{model_name.upper()} MODEL:")
            
            if isinstance(model_metrics, dict):
                if 'detection' in model_metrics:
                    det = model_metrics['detection']
                    print(f"  Detection - F1: {det.get('f1_weighted', 0):.4f}, ROC-AUC: {det.get('roc_auc', 0):.4f}")
                else:
                    print(f"  F1 Score: {model_metrics.get('f1_weighted', 0):.4f}")
                    print(f"  ROC-AUC: {model_metrics.get('roc_auc', 0):.4f}")
    
    def load_all_models(self):
        """Load all pre-trained models."""
        print("\nLoading pre-trained models...")
        
        try:
            self.traffic_model.load_model()
        except FileNotFoundError:
            print("Traffic model not found - needs training")
        
        try:
            self.pothole_model.load_model()
        except FileNotFoundError:
            print("Pothole model not found - needs training")
        
        try:
            self.fire_model.load_model()
        except FileNotFoundError:
            print("Fire model not found - needs training")
        
        try:
            self.streetlight_model.load_model()
        except FileNotFoundError:
            print("Streetlight model not found - needs training")
        
        try:
            self.parking_model.load_model()
        except FileNotFoundError:
            print("Parking model not found - needs training")
        
        # Connect models to speech interface
        self.speech.set_models(
            traffic=self.traffic_model,
            pothole=self.pothole_model,
            fire=self.fire_model,
            streetlight=self.streetlight_model,
            parking=self.parking_model
        )
        
        self.models_trained = True
        print("Models loaded successfully!")
    
    def run_demo_predictions(self):
        """Run demonstration predictions for all models."""
        print("\n" + "="*60)
        print("RUNNING DEMO PREDICTIONS")
        print("="*60)
        
        # Traffic Demo
        print("\n--- TRAFFIC PREDICTION ---")
        traffic_input = {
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
        level, name, conf, _ = self.traffic_model.predict_congestion(traffic_input)
        print(f"Input: Tuesday 8AM, clear weather, 65 vehicles")
        print(f"Prediction: {name} (Confidence: {conf:.1%})")
        
        # Pothole Demo
        print("\n--- POTHOLE DETECTION ---")
        pothole_input = {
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
        is_pothole, severity, name, conf, _ = self.pothole_model.detect_pothole(pothole_input)
        print(f"Prediction: {'Pothole' if is_pothole else 'No Pothole'} - {name}")
        print(f"Confidence: {conf:.1%}")
        
        # Fire Demo
        print("\n--- FIRE DETECTION ---")
        fire_input_normal = {
            'temperature': 22,
            'humidity': 50,
            'smoke_density': 2,
            'co_level': 5,
            'co2_level': 420,
            'flame_pixel_ratio': 0.01,
            'red_channel_mean': 90,
            'orange_ratio': 0.02,
            'motion_intensity': 5,
            'heat_signature': 28,
            'time_of_day': 14,
            'location_type': 0
        }
        is_fire, _, name, alert, conf, _ = self.fire_model.detect_fire(fire_input_normal)
        print(f"Normal conditions: {name} (Alert: {alert})")
        
        # Streetlight Demo
        print("\n--- STREETLIGHT STATUS ---")
        streetlight_input = {
            'voltage': 228,
            'current': 0.42,
            'power_consumption': 95,
            'operating_hours': 18000,
            'days_since_maintenance': 75,
            'ambient_light_level': 15,
            'temperature': 38,
            'humidity': 55,
            'vibration_level': 3,
            'power_fluctuations': 2,
            'age_years': 4,
            'light_type': 0,
            'weather_exposure': 0.5
        }
        is_failure, _, name, priority, conf, _ = self.streetlight_model.detect_failure(streetlight_input)
        print(f"Status: {name} (Failure: {is_failure})")
        print(f"Confidence: {conf:.1%}")
        
        # Parking Demo
        print("\n--- PARKING AVAILABILITY ---")
        parking_input = {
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
        avail_class, name, spaces, conf, details = self.parking_model.predict_parking(parking_input)
        print(f"Availability: {name}")
        print(f"Free Spaces: ~{spaces}")
        print(f"Recommendation: {details['recommendation']}")
    
    def start_voice_interface(self):
        """Start interactive voice interface."""
        if not self.models_trained:
            print("Please train or load models first!")
            return
        
        print("\n" + "="*60)
        print("STARTING VOICE INTERFACE")
        print("="*60)
        print("Speak commands like:")
        print("  - 'Check traffic conditions'")
        print("  - 'Detect potholes'")
        print("  - 'Any fire alerts?'")
        print("  - 'Street light status'")
        print("  - 'Find parking'")
        print("  - 'Help'")
        print("  - 'Quit'")
        print("="*60)
        
        self.speech.run_interactive_session()
    
    def run_text_interface(self):
        """Run text-based interface (no microphone needed)."""
        if not self.models_trained:
            print("Please train or load models first!")
            return
        
        print("\n" + "="*60)
        print("SMART CITY TEXT INTERFACE")
        print("="*60)
        print("Type commands like:")
        print("  - 'traffic'")
        print("  - 'pothole'")
        print("  - 'fire'")
        print("  - 'streetlight'")
        print("  - 'parking'")
        print("  - 'help'")
        print("  - 'quit'")
        print("="*60)
        
        while True:
            try:
                user_input = input("\n> Enter command: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                response = self.speech.process_text_command(user_input)
                print(f"\n📊 {response}")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break


def main():
    """Main entry point."""
    print("="*60)
    print("SMART CITY ML SYSTEM")
    print("="*60)
    
    system = SmartCitySystem()
    
    while True:
        print("\nOptions:")
        print("1. Generate training data")
        print("2. Train all models")
        print("3. Load existing models")
        print("4. Run demo predictions")
        print("5. Start voice interface")
        print("6. Start text interface")
        print("7. Exit")
        
        choice = input("\nEnter choice (1-7): ").strip()
        
        if choice == '1':
            system.generate_data()
        
        elif choice == '2':
            system.generate_data()  # Ensure data exists
            system.train_all_models()
        
        elif choice == '3':
            system.load_all_models()
        
        elif choice == '4':
            if not system.models_trained:
                print("Please train or load models first (option 2 or 3)")
            else:
                system.run_demo_predictions()
        
        elif choice == '5':
            if not system.models_trained:
                print("Please train or load models first (option 2 or 3)")
            else:
                system.start_voice_interface()
        
        elif choice == '6':
            if not system.models_trained:
                print("Please train or load models first (option 2 or 3)")
            else:
                system.run_text_interface()
        
        elif choice == '7':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1-7.")


if __name__ == "__main__":
    main()
