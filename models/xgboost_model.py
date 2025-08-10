import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
import os

from models.feature_extractor import FeatureExtractor

class XGBoostModel:
    """XGBoost model for URL threat detection."""
    
    def __init__(self, feature_extractor: FeatureExtractor = None):
        self.model = None
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.is_trained = False
        
    def train(self, urls: List[str], labels: List[int], 
              validation_split: float = 0.2) -> Dict:
        """Train the XGBoost model."""
        try:
            # Extract features
            X = self.feature_extractor.extract_all_features(urls, fit_scaler=True)
            y = np.array(labels)
            
            # Split data
            split_idx = int(len(X) * (1 - validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            # Initialize model with optimized parameters
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss',
                base_score=0.5
            )
            
            # Train model
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            # Evaluate model
            train_score = self.model.score(X_train, y_train)
            val_score = self.model.score(X_val, y_val)
            
            # Cross-validation score
            cv_folds = min(5, len(X) // 2)  # Ensure we don't have more folds than data points
            if cv_folds >= 2:
                cv_scores = cross_val_score(self.model, X, y, cv=cv_folds, scoring='accuracy')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
            else:
                cv_mean = train_score
                cv_std = 0.0
            
            # ROC AUC score
            y_pred_proba = self.model.predict_proba(X_val)[:, 1]
            try:
                roc_auc = roc_auc_score(y_val, y_pred_proba)
            except ValueError:
                # If only one class is present, set ROC AUC to 0.5
                roc_auc = 0.5
            
            self.is_trained = True
            
            return {
                'status': 'success',
                'train_accuracy': train_score,
                'validation_accuracy': val_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'roc_auc': roc_auc,
                'feature_importance': self.get_feature_importance()
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def predict(self, urls: List[str]) -> np.ndarray:
        """Predict threat labels for URLs."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X = self.feature_extractor.extract_all_features(urls)
        return self.model.predict(X)
    
    def predict_proba(self, urls: List[str]) -> np.ndarray:
        """Predict threat probabilities for URLs."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X = self.feature_extractor.extract_all_features(urls)
        return self.model.predict_proba(X)
    
    def get_feature_importance(self, top_n: int = 10) -> List[Dict]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            return []
        
        return self.feature_extractor.get_important_features(self.model, top_n)
    
    def evaluate(self, urls: List[str], labels: List[int]) -> Dict:
        """Evaluate model performance on test data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        X = self.feature_extractor.extract_all_features(urls)
        y = np.array(labels)
        
        # Make predictions
        y_pred = self.model.predict(X)
        y_pred_proba = self.model.predict_proba(X)[:, 1]
        
        # Calculate metrics
        accuracy = self.model.score(X, y)
        roc_auc = roc_auc_score(y, y_pred_proba)
        
        # Classification report
        report = classification_report(y, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        
        return {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist()
        }
    
    def hyperparameter_tuning(self, urls: List[str], labels: List[int]) -> Dict:
        """Perform hyperparameter tuning using GridSearchCV."""
        X = self.feature_extractor.extract_all_features(urls, fit_scaler=True)
        y = np.array(labels)
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.2],
            'subsample': [0.7, 0.8, 0.9]
        }
        
        # Initialize base model
        base_model = xgb.XGBClassifier(
            random_state=42,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        grid_search.fit(X, y)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'feature_extractor': self.feature_extractor,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.feature_extractor = model_data['feature_extractor']
            self.is_trained = model_data['is_trained']
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")
    
    def explain_prediction(self, url: str) -> Dict:
        """Explain prediction for a single URL."""
        if not self.is_trained:
            raise ValueError("Model must be trained before explanation")
        
        return self.feature_extractor.explain_prediction(url, self.model)
