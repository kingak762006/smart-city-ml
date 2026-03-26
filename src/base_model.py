"""
Base class for all ML models with common functionality.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    f1_score, roc_auc_score, classification_report, 
    confusion_matrix, accuracy_score, precision_score, recall_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
import seaborn as sns


class BaseModel(ABC):
    """Abstract base class for all smart city ML models."""
    
    def __init__(self, model_name, model_path='models'):
        self.model_name = model_name
        self.model_path = model_path
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.target_column = None
        self.is_trained = False
        
        os.makedirs(model_path, exist_ok=True)
    
    @abstractmethod
    def _get_model(self):
        """Return the ML model to use. Must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def _get_feature_columns(self):
        """Return list of feature column names."""
        pass
    
    @abstractmethod
    def _get_target_column(self):
        """Return target column name."""
        pass
    
    def load_data(self, filepath):
        """Load dataset from CSV file."""
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} samples from {filepath}")
        return df
    
    def preprocess_data(self, df, fit=True):
        """
        Preprocess data: handle categorical variables and scale features.
        
        Args:
            df: DataFrame with features and target
            fit: If True, fit the scaler and encoders; if False, only transform
            
        Returns:
            X: Preprocessed feature matrix
            y: Target vector
        """
        self.feature_columns = self._get_feature_columns()
        self.target_column = self._get_target_column()
        
        X = df[self.feature_columns].copy()
        y = df[self.target_column].copy()
        
        # Encode categorical columns
        for col in X.select_dtypes(include=['object']).columns:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col])
            else:
                X[col] = self.label_encoders[col].transform(X[col])
        
        # Scale features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, y.values
    
    def handle_imbalance(self, X, y):
        """Handle class imbalance using SMOTE."""
        unique, counts = np.unique(y, return_counts=True)
        imbalance_ratio = max(counts) / min(counts)
        
        if imbalance_ratio > 1.5:
            print(f"Class imbalance detected (ratio: {imbalance_ratio:.2f}). Applying SMOTE...")
            smote = SMOTE(random_state=42)
            X_resampled, y_resampled = smote.fit_resample(X, y)
            print(f"Resampled: {len(X)} -> {len(X_resampled)} samples")
            return X_resampled, y_resampled
        
        return X, y
    
    def train(self, df, test_size=0.2, handle_imbalance=True):
        """
        Train the model and evaluate using F1 score and ROC-AUC.
        
        Args:
            df: DataFrame with features and target
            test_size: Fraction of data for testing
            handle_imbalance: Whether to apply SMOTE
            
        Returns:
            Dictionary with evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        
        # Preprocess
        X, y = self.preprocess_data(df, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Handle imbalance
        if handle_imbalance:
            X_train, y_train = self.handle_imbalance(X_train, y_train)
        
        # Get and train model
        self.model = self._get_model()
        print(f"Training with {len(X_train)} samples...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        metrics = self.evaluate(X_test, y_test)
        
        # Cross-validation
        print("\nPerforming 5-fold cross-validation...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_f1 = cross_val_score(self.model, X, y, cv=cv, scoring='f1_weighted')
        print(f"CV F1 Score: {cv_f1.mean():.4f} (+/- {cv_f1.std()*2:.4f})")
        
        metrics['cv_f1_mean'] = cv_f1.mean()
        metrics['cv_f1_std'] = cv_f1.std()
        
        self.is_trained = True
        
        return metrics
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance.
        
        Returns:
            Dictionary with F1 score, ROC-AUC, and other metrics
        """
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)
        
        # Calculate metrics
        n_classes = len(np.unique(y_test))
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
            'f1_macro': f1_score(y_test, y_pred, average='macro'),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
        }
        
        # ROC-AUC (handle binary vs multiclass)
        if n_classes == 2:
            metrics['roc_auc'] = roc_auc_score(y_test, y_prob[:, 1])
        else:
            metrics['roc_auc'] = roc_auc_score(
                y_test, y_prob, multi_class='ovr', average='weighted'
            )
        
        # Print results
        print(f"\n{'='*40}")
        print("EVALUATION RESULTS")
        print(f"{'='*40}")
        print(f"Accuracy:     {metrics['accuracy']:.4f}")
        print(f"F1 (weighted):{metrics['f1_weighted']:.4f}")
        print(f"F1 (macro):   {metrics['f1_macro']:.4f}")
        print(f"Precision:    {metrics['precision']:.4f}")
        print(f"Recall:       {metrics['recall']:.4f}")
        print(f"ROC-AUC:      {metrics['roc_auc']:.4f}")
        print(f"{'='*40}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics
    
    def predict(self, input_data):
        """
        Make prediction on new data.
        
        Args:
            input_data: Dictionary or DataFrame with feature values
            
        Returns:
            Prediction and probability scores
        """
        if not self.is_trained and self.model is None:
            self.load_model()
        
        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])
        
        # Ensure all feature columns exist
        for col in self.feature_columns:
            if col not in input_data.columns:
                raise ValueError(f"Missing feature: {col}")
        
        X = input_data[self.feature_columns].copy()
        
        # Encode categorical columns
        for col in X.select_dtypes(include=['object']).columns:
            if col in self.label_encoders:
                X[col] = self.label_encoders[col].transform(X[col])
        
        X_scaled = self.scaler.transform(X)
        
        prediction = self.model.predict(X_scaled)
        probability = self.model.predict_proba(X_scaled)
        
        return prediction[0], probability[0]
    
    def save_model(self):
        """Save model, scaler, and encoders to disk."""
        model_file = os.path.join(self.model_path, f'{self.model_name}.pkl')
        
        save_dict = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column
        }
        
        joblib.dump(save_dict, model_file)
        print(f"Model saved to {model_file}")
    
    def load_model(self):
        """Load model from disk."""
        model_file = os.path.join(self.model_path, f'{self.model_name}.pkl')
        
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        save_dict = joblib.load(model_file)
        
        self.model = save_dict['model']
        self.scaler = save_dict['scaler']
        self.label_encoders = save_dict['label_encoders']
        self.feature_columns = save_dict['feature_columns']
        self.target_column = save_dict['target_column']
        self.is_trained = True
        
        print(f"Model loaded from {model_file}")
    
    def plot_confusion_matrix(self, X_test, y_test, class_names=None):
        """Plot confusion matrix."""
        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names
        )
        plt.title(f'{self.model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_path, f'{self.model_name}_confusion_matrix.png'))
        plt.close()
        print(f"Confusion matrix saved to {self.model_path}")
    
    def plot_feature_importance(self):
        """Plot feature importance if available."""
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            indices = np.argsort(importance)[::-1]
            
            plt.figure(figsize=(10, 6))
            plt.title(f'{self.model_name} - Feature Importance')
            plt.bar(range(len(importance)), importance[indices])
            plt.xticks(
                range(len(importance)),
                [self.feature_columns[i] for i in indices],
                rotation=45, ha='right'
            )
            plt.tight_layout()
            plt.savefig(os.path.join(self.model_path, f'{self.model_name}_feature_importance.png'))
            plt.close()
            print(f"Feature importance plot saved to {self.model_path}")
