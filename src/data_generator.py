"""
Synthetic data generator for all ML models.
In production, replace with real data collection.
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta
import random


class DataGenerator:
    """Generates synthetic datasets for training ML models."""
    
    def __init__(self, base_path='data'):
        self.base_path = base_path
        self._create_directories()
    
    def _create_directories(self):
        """Create necessary directories for data storage."""
        directories = ['traffic', 'pothole', 'fire', 'streetlight', 'parking']
        for dir_name in directories:
            path = os.path.join(self.base_path, dir_name)
            os.makedirs(path, exist_ok=True)
    
    def generate_traffic_data(self, n_samples=10000):
        """
        Generate traffic management dataset.
        
        Features:
        - hour: Hour of day (0-23)
        - day_of_week: Day (0=Monday, 6=Sunday)
        - month: Month (1-12)
        - is_holiday: Holiday flag
        - weather_condition: 0=Clear, 1=Rain, 2=Fog, 3=Snow
        - temperature: Temperature in Celsius
        - num_vehicles_upstream: Vehicle count from upstream sensors
        - avg_speed_upstream: Average speed from upstream
        - incident_nearby: Accident/incident flag
        - road_type: 0=Highway, 1=Arterial, 2=Local
        - num_lanes: Number of lanes
        - traffic_signal_timing: Current signal timing
        
        Target:
        - congestion_level: 0=Free flow, 1=Light, 2=Moderate, 3=Heavy, 4=Severe
        """
        np.random.seed(42)
        
        data = {
            'hour': np.random.randint(0, 24, n_samples),
            'day_of_week': np.random.randint(0, 7, n_samples),
            'month': np.random.randint(1, 13, n_samples),
            'is_holiday': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
            'weather_condition': np.random.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.25, 0.1, 0.05]),
            'temperature': np.random.normal(20, 10, n_samples).clip(-10, 45),
            'num_vehicles_upstream': np.random.poisson(50, n_samples),
            'avg_speed_upstream': np.random.normal(60, 20, n_samples).clip(5, 120),
            'incident_nearby': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
            'road_type': np.random.choice([0, 1, 2], n_samples, p=[0.3, 0.4, 0.3]),
            'num_lanes': np.random.choice([1, 2, 3, 4], n_samples, p=[0.1, 0.3, 0.4, 0.2]),
            'traffic_signal_timing': np.random.randint(30, 120, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate realistic congestion levels based on features
        congestion_score = (
            (df['hour'].apply(lambda x: 2 if 7 <= x <= 9 or 17 <= x <= 19 else 0)) +
            (df['day_of_week'].apply(lambda x: -1 if x >= 5 else 1)) +
            (df['weather_condition'] * 0.5) +
            (df['num_vehicles_upstream'] / 30) +
            ((80 - df['avg_speed_upstream']) / 20) +
            (df['incident_nearby'] * 2) +
            (np.random.normal(0, 0.5, n_samples))
        )
        
        # Convert score to congestion level
        df['congestion_level'] = pd.cut(
            congestion_score,
            bins=[-np.inf, 1, 2.5, 4, 5.5, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(int)
        
        # Save dataset
        filepath = os.path.join(self.base_path, 'traffic', 'traffic_data.csv')
        df.to_csv(filepath, index=False)
        print(f"Traffic data saved: {filepath} ({len(df)} samples)")
        
        return df
    
    def generate_pothole_data(self, n_samples=8000):
        """
        Generate pothole detection dataset (tabular features from image analysis).
        
        Features:
        - mean_intensity: Mean pixel intensity of ROI
        - std_intensity: Standard deviation of intensity
        - edge_density: Edge pixel ratio
        - dark_pixel_ratio: Ratio of dark pixels
        - texture_contrast: GLCM contrast
        - texture_homogeneity: GLCM homogeneity
        - circularity: Shape circularity
        - aspect_ratio: Bounding box aspect ratio
        - area_ratio: Area to bounding box ratio
        - depth_estimate: Estimated depth from shadow analysis
        - road_surface_type: 0=Asphalt, 1=Concrete, 2=Gravel
        - weather_visibility: Visibility score
        
        Target:
        - is_pothole: Binary classification (0=No, 1=Yes)
        - severity: 0=None, 1=Minor, 2=Moderate, 3=Severe (for positive cases)
        """
        np.random.seed(43)
        
        # Generate pothole samples
        n_potholes = int(n_samples * 0.4)
        n_non_potholes = n_samples - n_potholes
        
        # Pothole characteristics
        pothole_data = {
            'mean_intensity': np.random.normal(60, 20, n_potholes).clip(10, 100),
            'std_intensity': np.random.normal(35, 10, n_potholes).clip(15, 60),
            'edge_density': np.random.normal(0.25, 0.08, n_potholes).clip(0.1, 0.5),
            'dark_pixel_ratio': np.random.normal(0.45, 0.15, n_potholes).clip(0.2, 0.8),
            'texture_contrast': np.random.normal(150, 50, n_potholes).clip(50, 300),
            'texture_homogeneity': np.random.normal(0.3, 0.1, n_potholes).clip(0.1, 0.6),
            'circularity': np.random.normal(0.6, 0.2, n_potholes).clip(0.2, 1.0),
            'aspect_ratio': np.random.normal(1.2, 0.4, n_potholes).clip(0.5, 3.0),
            'area_ratio': np.random.normal(0.5, 0.15, n_potholes).clip(0.2, 0.9),
            'depth_estimate': np.random.exponential(3, n_potholes).clip(1, 15),
            'road_surface_type': np.random.choice([0, 1, 2], n_potholes, p=[0.6, 0.3, 0.1]),
            'weather_visibility': np.random.normal(0.8, 0.15, n_potholes).clip(0.3, 1.0),
            'is_pothole': np.ones(n_potholes, dtype=int)
        }
        
        # Non-pothole characteristics (shadows, stains, cracks)
        non_pothole_data = {
            'mean_intensity': np.random.normal(100, 30, n_non_potholes).clip(40, 180),
            'std_intensity': np.random.normal(20, 8, n_non_potholes).clip(5, 45),
            'edge_density': np.random.normal(0.12, 0.06, n_non_potholes).clip(0.02, 0.3),
            'dark_pixel_ratio': np.random.normal(0.2, 0.1, n_non_potholes).clip(0.05, 0.5),
            'texture_contrast': np.random.normal(80, 40, n_non_potholes).clip(10, 200),
            'texture_homogeneity': np.random.normal(0.5, 0.15, n_non_potholes).clip(0.2, 0.9),
            'circularity': np.random.normal(0.4, 0.25, n_non_potholes).clip(0.1, 1.0),
            'aspect_ratio': np.random.normal(2.0, 1.0, n_non_potholes).clip(0.3, 5.0),
            'area_ratio': np.random.normal(0.35, 0.2, n_non_potholes).clip(0.1, 0.8),
            'depth_estimate': np.random.exponential(0.5, n_non_potholes).clip(0, 3),
            'road_surface_type': np.random.choice([0, 1, 2], n_non_potholes, p=[0.6, 0.3, 0.1]),
            'weather_visibility': np.random.normal(0.8, 0.15, n_non_potholes).clip(0.3, 1.0),
            'is_pothole': np.zeros(n_non_potholes, dtype=int)
        }
        
        # Combine datasets
        df_pothole = pd.DataFrame(pothole_data)
        df_non_pothole = pd.DataFrame(non_pothole_data)
        df = pd.concat([df_pothole, df_non_pothole], ignore_index=True)
        
        # Generate severity for potholes based on depth and area
        severity_score = (
            df['depth_estimate'] * 0.4 +
            df['dark_pixel_ratio'] * 5 +
            df['texture_contrast'] / 100
        )
        df['severity'] = 0
        pothole_mask = df['is_pothole'] == 1
        df.loc[pothole_mask, 'severity'] = pd.cut(
            severity_score[pothole_mask],
            bins=[-np.inf, 2, 4, 6, np.inf],
            labels=[1, 2, 3, 4]
        ).astype(int)
        
        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        filepath = os.path.join(self.base_path, 'pothole', 'pothole_data.csv')
        df.to_csv(filepath, index=False)
        print(f"Pothole data saved: {filepath} ({len(df)} samples)")
        
        return df
    
    def generate_fire_data(self, n_samples=8000):
        """
        Generate fire detection dataset.
        
        Features (from sensor data and image analysis):
        - temperature: Ambient temperature
        - humidity: Relative humidity
        - smoke_density: Smoke sensor reading
        - co_level: Carbon monoxide level (ppm)
        - co2_level: Carbon dioxide level (ppm)
        - flame_pixel_ratio: Ratio of flame-colored pixels
        - red_channel_mean: Mean of red channel
        - orange_ratio: Orange pixel ratio
        - motion_intensity: Movement detected
        - heat_signature: Thermal camera reading
        - time_of_day: Hour (0-23)
        - location_type: 0=Residential, 1=Commercial, 2=Industrial, 3=Forest
        
        Target:
        - is_fire: Binary classification
        - fire_type: 0=None, 1=Small, 2=Medium, 3=Large
        """
        np.random.seed(44)
        
        n_fire = int(n_samples * 0.3)
        n_no_fire = n_samples - n_fire
        
        # Fire samples
        fire_data = {
            'temperature': np.random.normal(45, 15, n_fire).clip(25, 100),
            'humidity': np.random.normal(25, 10, n_fire).clip(5, 50),
            'smoke_density': np.random.exponential(50, n_fire).clip(10, 200),
            'co_level': np.random.exponential(100, n_fire).clip(20, 500),
            'co2_level': np.random.normal(2000, 500, n_fire).clip(800, 5000),
            'flame_pixel_ratio': np.random.beta(3, 2, n_fire) * 0.4,
            'red_channel_mean': np.random.normal(180, 30, n_fire).clip(120, 255),
            'orange_ratio': np.random.beta(4, 2, n_fire) * 0.5,
            'motion_intensity': np.random.exponential(30, n_fire).clip(5, 100),
            'heat_signature': np.random.normal(150, 50, n_fire).clip(60, 300),
            'time_of_day': np.random.randint(0, 24, n_fire),
            'location_type': np.random.choice([0, 1, 2, 3], n_fire, p=[0.3, 0.3, 0.25, 0.15]),
            'is_fire': np.ones(n_fire, dtype=int)
        }
        
        # No fire samples (normal conditions, false positives like sunsets, reflections)
        no_fire_data = {
            'temperature': np.random.normal(22, 8, n_no_fire).clip(0, 40),
            'humidity': np.random.normal(50, 15, n_no_fire).clip(20, 90),
            'smoke_density': np.random.exponential(3, n_no_fire).clip(0, 20),
            'co_level': np.random.normal(5, 3, n_no_fire).clip(0, 20),
            'co2_level': np.random.normal(450, 100, n_no_fire).clip(300, 800),
            'flame_pixel_ratio': np.random.beta(1, 10, n_no_fire) * 0.15,
            'red_channel_mean': np.random.normal(100, 40, n_no_fire).clip(30, 180),
            'orange_ratio': np.random.beta(1, 5, n_no_fire) * 0.2,
            'motion_intensity': np.random.exponential(5, n_no_fire).clip(0, 30),
            'heat_signature': np.random.normal(30, 10, n_no_fire).clip(15, 60),
            'time_of_day': np.random.randint(0, 24, n_no_fire),
            'location_type': np.random.choice([0, 1, 2, 3], n_no_fire, p=[0.4, 0.35, 0.15, 0.1]),
            'is_fire': np.zeros(n_no_fire, dtype=int)
        }
        
        df_fire = pd.DataFrame(fire_data)
        df_no_fire = pd.DataFrame(no_fire_data)
        df = pd.concat([df_fire, df_no_fire], ignore_index=True)
        
        # Generate fire severity
        fire_severity_score = (
            df['smoke_density'] / 50 +
            df['flame_pixel_ratio'] * 10 +
            df['heat_signature'] / 50
        )
        df['fire_type'] = 0
        fire_mask = df['is_fire'] == 1
        df.loc[fire_mask, 'fire_type'] = pd.cut(
            fire_severity_score[fire_mask],
            bins=[-np.inf, 3, 5, 7, np.inf],
            labels=[1, 2, 3, 4]
        ).astype(int)
        
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        filepath = os.path.join(self.base_path, 'fire', 'fire_data.csv')
        df.to_csv(filepath, index=False)
        print(f"Fire data saved: {filepath} ({len(df)} samples)")
        
        return df
    
    def generate_streetlight_data(self, n_samples=10000):
        """
        Generate street light failure detection dataset.
        
        Features:
        - voltage: Current voltage reading
        - current: Current draw (amps)
        - power_consumption: Wattage
        - operating_hours: Total hours since installation
        - days_since_maintenance: Days since last check
        - ambient_light_level: Surrounding light sensor
        - temperature: Operating temperature
        - humidity: Environmental humidity
        - vibration_level: Vibration sensor reading
        - power_fluctuations: Count of power spikes in last 24h
        - age_years: Age of the light fixture
        - light_type: 0=LED, 1=HPS, 2=Metal Halide, 3=Fluorescent
        - weather_exposure: Exposure score (sheltered to fully exposed)
        
        Target:
        - is_failure: Binary (0=Working, 1=Failed/Failing)
        - failure_type: 0=None, 1=Bulb, 2=Electrical, 3=Sensor, 4=Physical
        """
        np.random.seed(45)
        
        n_failures = int(n_samples * 0.25)
        n_working = n_samples - n_failures
        
        # Working lights
        working_data = {
            'voltage': np.random.normal(230, 5, n_working).clip(215, 245),
            'current': np.random.normal(0.4, 0.05, n_working).clip(0.3, 0.6),
            'power_consumption': np.random.normal(90, 15, n_working).clip(50, 150),
            'operating_hours': np.random.exponential(15000, n_working).clip(100, 50000),
            'days_since_maintenance': np.random.exponential(60, n_working).clip(1, 365),
            'ambient_light_level': np.random.uniform(0, 100, n_working),
            'temperature': np.random.normal(35, 10, n_working).clip(10, 70),
            'humidity': np.random.normal(50, 20, n_working).clip(10, 95),
            'vibration_level': np.random.exponential(2, n_working).clip(0, 15),
            'power_fluctuations': np.random.poisson(2, n_working),
            'age_years': np.random.exponential(3, n_working).clip(0.1, 15),
            'light_type': np.random.choice([0, 1, 2, 3], n_working, p=[0.5, 0.25, 0.15, 0.1]),
            'weather_exposure': np.random.uniform(0, 1, n_working),
            'is_failure': np.zeros(n_working, dtype=int)
        }
        
        # Failing/failed lights
        failure_data = {
            'voltage': np.concatenate([
                np.random.normal(200, 20, n_failures // 2).clip(150, 220),
                np.random.normal(250, 15, n_failures // 2).clip(245, 280)
            ]),
            'current': np.where(
                np.random.rand(n_failures) < 0.5,
                np.random.normal(0.1, 0.05, n_failures).clip(0, 0.2),
                np.random.normal(0.8, 0.1, n_failures).clip(0.6, 1.2)
),
            'power_consumption': np.random.normal(40, 30, n_failures).clip(0, 200),
            'operating_hours': np.random.exponential(35000, n_failures).clip(20000, 80000),
            'days_since_maintenance': np.random.exponential(200, n_failures).clip(90, 730),
            'ambient_light_level': np.random.uniform(0, 100, n_failures),
            'temperature': np.random.normal(55, 20, n_failures).clip(20, 100),
            'humidity': np.random.normal(60, 25, n_failures).clip(10, 100),
            'vibration_level': np.random.exponential(8, n_failures).clip(2, 30),
            'power_fluctuations': np.random.poisson(10, n_failures),
            'age_years': np.random.exponential(8, n_failures).clip(3, 20),
            'light_type': np.random.choice([0, 1, 2, 3], n_failures, p=[0.2, 0.35, 0.25, 0.2]),
            'weather_exposure': np.random.uniform(0.3, 1, n_failures),
            'is_failure': np.ones(n_failures, dtype=int)
        }
        
        df_working = pd.DataFrame(working_data)
        df_failure = pd.DataFrame(failure_data)
        df = pd.concat([df_working, df_failure], ignore_index=True)
        
        # Assign failure types
        df['failure_type'] = 0
        failure_mask = df['is_failure'] == 1
        df.loc[failure_mask, 'failure_type'] = np.random.choice(
            [1, 2, 3, 4],
            size=failure_mask.sum(),
            p=[0.4, 0.3, 0.15, 0.15]
        )
        
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        filepath = os.path.join(self.base_path, 'streetlight', 'streetlight_data.csv')
        df.to_csv(filepath, index=False)
        print(f"Streetlight data saved: {filepath} ({len(df)} samples)")
        
        return df
    
    def generate_parking_data(self, n_samples=12000):
        """
        Generate parking availability prediction dataset.
        
        Features:
        - hour: Hour of day
        - day_of_week: Day (0=Monday)
        - month: Month
        - is_holiday: Holiday flag
        - is_event_nearby: Event within 1km
        - weather_condition: 0=Clear, 1=Rain, 2=Snow
        - temperature: Temperature
        - parking_lot_capacity: Total spaces
        - lot_type: 0=Street, 1=Surface, 2=Garage, 3=Underground
        - distance_to_center: Distance to city center (km)
        - nearby_poi_count: Points of interest nearby
        - public_transit_access: Transit accessibility score
        - hourly_rate: Parking cost per hour
        - previous_hour_occupancy: Occupancy rate in previous hour
        
        Target:
        - free_spaces: Number of available spaces
        - occupancy_rate: Percentage occupied (for classification)
        """
        np.random.seed(46)
        
        data = {
            'hour': np.random.randint(0, 24, n_samples),
            'day_of_week': np.random.randint(0, 7, n_samples),
            'month': np.random.randint(1, 13, n_samples),
            'is_holiday': np.random.choice([0, 1], n_samples, p=[0.93, 0.07]),
            'is_event_nearby': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
            'weather_condition': np.random.choice([0, 1, 2], n_samples, p=[0.7, 0.2, 0.1]),
            'temperature': np.random.normal(18, 12, n_samples).clip(-10, 40),
            'parking_lot_capacity': np.random.choice([20, 50, 100, 200, 500], n_samples, p=[0.15, 0.25, 0.3, 0.2, 0.1]),
            'lot_type': np.random.choice([0, 1, 2, 3], n_samples, p=[0.2, 0.35, 0.3, 0.15]),
            'distance_to_center': np.random.exponential(2, n_samples).clip(0.1, 15),
            'nearby_poi_count': np.random.poisson(5, n_samples),
            'public_transit_access': np.random.uniform(0, 1, n_samples),
            'hourly_rate': np.random.choice([0, 1, 2, 3, 5, 8, 10], n_samples, p=[0.1, 0.15, 0.25, 0.2, 0.15, 0.1, 0.05]),
        }
        
        df = pd.DataFrame(data)
        
        # Calculate base occupancy rate
        occupancy = (
            0.3 +
            (df['hour'].apply(lambda x: 0.3 if 9 <= x <= 18 else -0.1)) +
            (df['day_of_week'].apply(lambda x: -0.15 if x >= 5 else 0.1)) +
            (df['is_event_nearby'] * 0.25) +
            (df['weather_condition'].apply(lambda x: 0.1 if x > 0 else 0)) +
            (-df['distance_to_center'] * 0.03) +
            (df['nearby_poi_count'] * 0.02) +
            (-df['hourly_rate'] * 0.02) +
            np.random.normal(0, 0.1, n_samples)
        ).clip(0.05, 0.98)
        
        df['occupancy_rate'] = occupancy
        df['previous_hour_occupancy'] = (occupancy + np.random.normal(0, 0.05, n_samples)).clip(0, 1)
        df['free_spaces'] = ((1 - occupancy) * df['parking_lot_capacity']).astype(int)
        
        # Classify occupancy
        df['availability_class'] = pd.cut(
            1 - df['occupancy_rate'],
            bins=[0, 0.1, 0.3, 0.5, 1.0],
            labels=[0, 1, 2, 3]  # 0=Full, 1=Limited, 2=Available, 3=Plenty
        ).astype(int)
        
        filepath = os.path.join(self.base_path, 'parking', 'parking_data.csv')
        df.to_csv(filepath, index=False)
        print(f"Parking data saved: {filepath} ({len(df)} samples)")
        
        return df
    
    def generate_all_datasets(self):
        """Generate all datasets."""
        print("Generating all datasets...\n")
        self.generate_traffic_data()
        self.generate_pothole_data()
        self.generate_fire_data()
        self.generate_streetlight_data()
        self.generate_parking_data()
        print("\nAll datasets generated successfully!")


if __name__ == "__main__":
    generator = DataGenerator()
    generator.generate_all_datasets()
