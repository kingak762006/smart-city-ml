"""
Speech Recognition Interface for Smart City System
Provides voice-controlled access to all prediction models.
"""

import speech_recognition as sr
import pyttsx3
import re
from typing import Optional, Tuple, Dict, Any


class SpeechInterface:
    """Voice interface for smart city ML models."""
    
    def __init__(self):
        # Initialize speech recognition
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Initialize text-to-speech
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)  # Speed
        self.engine.setProperty('volume', 0.9)
        
        # Model references (to be set externally)
        self.traffic_model = None
        self.pothole_model = None
        self.fire_model = None
        self.streetlight_model = None
        self.parking_model = None
        
        # Command patterns
        self.commands = {
            'traffic': ['traffic', 'congestion', 'road condition', 'highway'],
            'pothole': ['pothole', 'road damage', 'hole', 'road defect'],
            'fire': ['fire', 'smoke', 'burning', 'flame', 'emergency'],
            'streetlight': ['street light', 'streetlight', 'lamp', 'light failure', 'lighting'],
            'parking': ['parking', 'park', 'free space', 'available spot'],
            'help': ['help', 'commands', 'what can you do', 'options'],
            'quit': ['quit', 'exit', 'stop', 'goodbye', 'bye']
        }
    
    def set_models(self, traffic=None, pothole=None, fire=None, 
                   streetlight=None, parking=None):
        """Set model references."""
        self.traffic_model = traffic
        self.pothole_model = pothole
        self.fire_model = fire
        self.streetlight_model = streetlight
        self.parking_model = parking
    
    def speak(self, text: str):
        """Convert text to speech."""
        print(f"🔊 Assistant: {text}")
        self.engine.say(text)
        self.engine.runAndWait()
    
    def listen(self, timeout: int = 5, phrase_limit: int = 10) -> Optional[str]:
        """
        Listen for voice input.
        
        Args:
            timeout: How long to wait for speech to start
            phrase_limit: Maximum length of phrase
            
        Returns:
            Recognized text or None
        """
        with self.microphone as source:
            print("\n🎤 Listening...")
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            
            try:
                audio = self.recognizer.listen(
                    source, 
                    timeout=timeout,
                    phrase_time_limit=phrase_limit
                )
                
                text = self.recognizer.recognize_google(audio)
                print(f"📝 You said: {text}")
                return text.lower()
                
            except sr.WaitTimeoutError:
                print("⏰ No speech detected")
                return None
            except sr.UnknownValueError:
                print("❓ Could not understand audio")
                return None
            except sr.RequestError as e:
                print(f"❌ Speech recognition error: {e}")
                return None
    
    def identify_command(self, text: str) -> Tuple[str, str]:
        """
        Identify command type from spoken text.
        
        Returns:
            Tuple of (command_type, original_text)
        """
        if not text:
            return 'unknown', ''
        
        for cmd_type, keywords in self.commands.items():
            for keyword in keywords:
                if keyword in text:
                    return cmd_type, text
        
        return 'unknown', text
    
    def extract_parameters(self, text: str, param_type: str) -> Dict[str, Any]:
        """
        Extract parameters from spoken text.
        
        Args:
            text: Spoken text
            param_type: Type of parameters to extract
            
        Returns:
            Dictionary of extracted parameters
        """
        params = {}
        
        # Extract time mentions
        hour_match = re.search(r'(\d{1,2})\s*(?:o\'?clock|am|pm|hours?)', text)
        if hour_match:
            hour = int(hour_match.group(1))
            if 'pm' in text and hour < 12:
                hour += 12
            params['hour'] = hour
        
        # Extract day mentions
        days = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
        for i, day in enumerate(days):
            if day in text:
                params['day_of_week'] = i
                break
        
        # Extract weather mentions
        if any(w in text for w in ['rain', 'rainy', 'raining']):
            params['weather_condition'] = 1
        elif any(w in text for w in ['snow', 'snowy', 'snowing']):
            params['weather_condition'] = 2
        elif any(w in text for w in ['clear', 'sunny']):
            params['weather_condition'] = 0
        
        # Extract severity/intensity mentions
        if any(w in text for w in ['severe', 'serious', 'bad', 'heavy']):
            params['severity'] = 'high'
        elif any(w in text for w in ['moderate', 'medium']):
            params['severity'] = 'medium'
        elif any(w in text for w in ['light', 'minor', 'small']):
            params['severity'] = 'low'
        
        # Extract location type mentions
        if 'highway' in text:
            params['road_type'] = 0
        elif 'street' in text or 'local' in text:
            params['road_type'] = 2
        elif 'arterial' in text or 'main road' in text:
            params['road_type'] = 1
        
        return params
    
    def process_traffic_command(self, text: str) -> str:
        """Process traffic-related commands."""
        if not self.traffic_model:
            return "Traffic model is not available."
        
        params = self.extract_parameters(text, 'traffic')
        
        # Build input with defaults
        input_data = {
            'hour': params.get('hour', 8),
            'day_of_week': params.get('day_of_week', 1),
            'month': 6,
            'is_holiday': 0,
            'weather_condition': params.get('weather_condition', 0),
            'temperature': 22,
            'num_vehicles_upstream': 55,
            'avg_speed_upstream': 50,
            'incident_nearby': 0,
            'road_type': params.get('road_type', 1),
            'num_lanes': 3,
            'traffic_signal_timing': 60
        }
        
        try:
            level, name, confidence, _ = self.traffic_model.predict_congestion(input_data)
            recommendations = self.traffic_model.get_recommendations(level, input_data)
            
            response = f"Traffic prediction: {name} with {confidence:.0%} confidence. "
            if recommendations:
                response += f"Recommendation: {recommendations[0]}"
            
            return response
            
        except Exception as e:
            return f"Error processing traffic prediction: {str(e)}"
    
    def process_pothole_command(self, text: str) -> str:
        """Process pothole-related commands."""
        if not self.pothole_model:
            return "Pothole detection model is not available."
        
        # Use default test data for demo
        input_data = {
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
        
        try:
            is_pothole, severity, name, conf, details = self.pothole_model.detect_pothole(input_data)
            priority = self.pothole_model.get_repair_priority(severity)
            
            if is_pothole:
                return f"Pothole detected: {name} with {conf:.0%} confidence. Priority: {priority}"
            else:
                return f"No pothole detected. Confidence: {conf:.0%}"
                
        except Exception as e:
            return f"Error processing pothole detection: {str(e)}"
    
    def process_fire_command(self, text: str) -> str:
        """Process fire-related commands."""
        if not self.fire_model:
            return "Fire detection model is not available."
        
        # Use default test data
        input_data = {
            'temperature': 25,
            'humidity': 45,
            'smoke_density': 5,
            'co_level': 8,
            'co2_level': 500,
            'flame_pixel_ratio': 0.02,
            'red_channel_mean': 95,
            'orange_ratio': 0.05,
            'motion_intensity': 10,
            'heat_signature': 35,
            'time_of_day': 14,
            'location_type': 0
        }
        
        try:
            is_fire, f_type, name, alert, conf, details = self.fire_model.detect_fire(input_data)
            
            if is_fire:
                return f"Fire detected! Type: {name}. Alert level: {alert}. Confidence: {conf:.0%}"
            else:
                risks = details.get('risk_factors', ['None'])
                return f"No fire detected. Risk factors: {risks[0]}"
                
        except Exception as e:
            return f"Error processing fire detection: {str(e)}"
    
    def process_streetlight_command(self, text: str) -> str:
        """Process streetlight-related commands."""
        if not self.streetlight_model:
            return "Streetlight detection model is not available."
        
        input_data = {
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
        
        try:
            is_failure, f_type, name, priority, conf, details = self.streetlight_model.detect_failure(input_data)
            
            if is_failure:
                return f"Streetlight failure detected: {name}. Priority: {priority}. Confidence: {conf:.0%}"
            else:
                health = details.get('health_metrics', {})
                return f"Streetlight operational. Voltage: {health.get('voltage', 'Normal')}, Age: {health.get('age', 'Good')}"
                
        except Exception as e:
            return f"Error processing streetlight detection: {str(e)}"
    
    def process_parking_command(self, text: str) -> str:
        """Process parking-related commands."""
        if not self.parking_model:
            return "Parking prediction model is not available."
        
        params = self.extract_parameters(text, 'parking')
        
        input_data = {
            'hour': params.get('hour', 10),
            'day_of_week': params.get('day_of_week', 2),
            'month': 7,
            'is_holiday': 0,
            'is_event_nearby': 0,
            'weather_condition': params.get('weather_condition', 0),
            'temperature': 25,
            'parking_lot_capacity': 100,
            'lot_type': 2,
            'distance_to_center': 1.5,
            'nearby_poi_count': 8,
            'public_transit_access': 0.7,
            'hourly_rate': 3,
            'previous_hour_occupancy': 0.6
        }
        
        try:
            avail_class, name, spaces, conf, details = self.parking_model.predict_parking(input_data)
            
            response = f"Parking availability: {name}. Approximately {spaces} free spaces. "
            response += details.get('recommendation', '')
            
            return response
            
        except Exception as e:
            return f"Error processing parking prediction: {str(e)}"
    
    def get_help_text(self) -> str:
        """Return help message."""
        return """
        I can help you with the following:
        - Traffic: Check traffic conditions and congestion
        - Pothole: Detect road damage and potholes
        - Fire: Check fire detection and alerts
        - Streetlight: Check street light status
        - Parking: Find parking availability
        
        Just speak naturally, like "Check traffic conditions" or "Is there parking available?"
        Say "quit" to exit.
        """
    
    def run_interactive_session(self):
        """Run interactive voice session."""
        self.speak("Smart City Assistant ready. How can I help you?")
        
        while True:
            text = self.listen()
            
            if not text:
                self.speak("I didn't catch that. Please try again or say help for options.")
                continue
            
            cmd_type, original = self.identify_command(text)
            
            if cmd_type == 'quit':
                self.speak("Goodbye! Stay safe.")
                break
            
            elif cmd_type == 'help':
                self.speak(self.get_help_text())
            
            elif cmd_type == 'traffic':
                response = self.process_traffic_command(text)
                self.speak(response)
            
            elif cmd_type == 'pothole':
                response = self.process_pothole_command(text)
                self.speak(response)
            
            elif cmd_type == 'fire':
                response = self.process_fire_command(text)
                self.speak(response)
            
            elif cmd_type == 'streetlight':
                response = self.process_streetlight_command(text)
                self.speak(response)
            
            elif cmd_type == 'parking':
                response = self.process_parking_command(text)
                self.speak(response)
            
            else:
                self.speak("I'm not sure what you're asking. Say help for a list of commands.")
    
    def process_text_command(self, text: str) -> str:
        """
        Process a text command (for non-voice usage).
        
        Args:
            text: Command text
            
        Returns:
            Response string
        """
        cmd_type, _ = self.identify_command(text.lower())
        
        processors = {
            'traffic': self.process_traffic_command,
            'pothole': self.process_pothole_command,
            'fire': self.process_fire_command,
            'streetlight': self.process_streetlight_command,
            'parking': self.process_parking_command,
            'help': lambda x: self.get_help_text()
        }
        
        processor = processors.get(cmd_type)
        
        if processor:
            return processor(text)
        else:
            return "Unknown command. Type 'help' for available commands."


def test_speech_interface():
    """Test the speech interface."""
    interface = SpeechInterface()
    
    # Test text commands
    test_commands = [
        "What's the traffic like?",
        "Check for potholes",
        "Any fire alerts?",
        "Is the street light working?",
        "Find parking near downtown"
    ]
    
    print("Testing text commands:\n")
    for cmd in test_commands:
        print(f"Command: {cmd}")
        response = interface.process_text_command(cmd)
        print(f"Response: {response}\n")


if __name__ == "__main__":
    test_speech_interface()
