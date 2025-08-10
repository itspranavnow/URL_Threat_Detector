import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
import os

from models.xgboost_model import XGBoostModel
from models.transformer_model import TransformerModel

class EnsembleModel:
    """Ensemble model combining XGBoost and Transformer predictions."""
    
    def __init__(self, xgboost_model: XGBoostModel = None, 
                 transformer_model: TransformerModel = None,
                 weights: Tuple[float, float] = (0.5, 0.5)):
        self.xgboost_model = xgboost_model or XGBoostModel()
        self.transformer_model = transformer_model or TransformerModel()
        self.weights = weights  # (xgboost_weight, transformer_weight)
        self.is_trained = False
        
    def train(self, urls: List[str], labels: List[int], 
              train_transformer: bool = True) -> Dict:
        """Train both models in the ensemble."""
        try:
            results = {}
            
            # Train XGBoost model
            print("Training XGBoost model...")
            xgb_result = self.xgboost_model.train(urls, labels)
            results['xgboost'] = xgb_result
            
            # Train Transformer model if requested
            if train_transformer:
                print("Training Transformer model...")
                transformer_result = self.transformer_model.train(urls, labels)
                results['transformer'] = transformer_result
            
            # Check if both models are trained
            if (xgb_result['status'] == 'success' and 
                (not train_transformer or transformer_result['status'] == 'success')):
                self.is_trained = True
                
                # Evaluate ensemble performance
                ensemble_metrics = self.evaluate(urls, labels)
                results['ensemble'] = ensemble_metrics
            
            return results
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def predict(self, urls: List[str]) -> np.ndarray:
        """Get ensemble predictions."""
        if not self.is_trained:
            raise ValueError("Models must be trained before making predictions")
        
        # Get predictions from both models
        xgb_proba = self.xgboost_model.predict_proba(urls)[:, 1]  # Probability of malicious
        transformer_proba = self.transformer_model.predict_proba(urls)[:, 1]  # Probability of malicious
        
        # Weighted average
        ensemble_proba = (self.weights[0] * xgb_proba + 
                         self.weights[1] * transformer_proba)
        
        # Convert to binary predictions
        predictions = (ensemble_proba > 0.5).astype(int)
        
        return predictions
    
    def predict_proba(self, urls: List[str]) -> np.ndarray:
        """Get ensemble probability predictions."""
        if not self.is_trained:
            raise ValueError("Models must be trained before making predictions")
        
        # Get predictions from both models
        xgb_proba = self.xgboost_model.predict_proba(urls)[:, 1]  # Probability of malicious
        transformer_proba = self.transformer_model.predict_proba(urls)[:, 1]  # Probability of malicious
        
        # Weighted average
        ensemble_proba = (self.weights[0] * xgb_proba + 
                         self.weights[1] * transformer_proba)
        
        # Return probabilities for both classes
        return np.column_stack([1 - ensemble_proba, ensemble_proba])
    
    def evaluate(self, urls: List[str], labels: List[int]) -> Dict:
        """Evaluate ensemble performance."""
        if not self.is_trained:
            raise ValueError("Models must be trained before evaluation")
        
        # Get individual model predictions
        xgb_proba = self.xgboost_model.predict_proba(urls)[:, 1]
        transformer_proba = self.transformer_model.predict_proba(urls)[:, 1]
        
        # Ensemble predictions
        ensemble_proba = (self.weights[0] * xgb_proba + 
                         self.weights[1] * transformer_proba)
        ensemble_pred = (ensemble_proba > 0.5).astype(int)
        
        y_true = np.array(labels)
        
        # Calculate metrics
        accuracy = np.mean(ensemble_pred == y_true)
        roc_auc = roc_auc_score(y_true, ensemble_proba)
        
        # Classification report
        report = classification_report(y_true, ensemble_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, ensemble_pred)
        
        # Individual model metrics
        xgb_accuracy = np.mean((xgb_proba > 0.5).astype(int) == y_true)
        transformer_accuracy = np.mean((transformer_proba > 0.5).astype(int) == y_true)
        
        return {
            'ensemble_accuracy': accuracy,
            'ensemble_roc_auc': roc_auc,
            'xgboost_accuracy': xgb_accuracy,
            'transformer_accuracy': transformer_accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': ensemble_pred.tolist(),
            'probabilities': ensemble_proba.tolist(),
            'individual_probabilities': {
                'xgboost': xgb_proba.tolist(),
                'transformer': transformer_proba.tolist()
            }
        }
    
    def get_model_agreement(self, urls: List[str]) -> Dict:
        """Analyze agreement between individual models."""
        if not self.is_trained:
            raise ValueError("Models must be trained before analysis")
        
        # Get predictions from both models
        xgb_pred = self.xgboost_model.predict(urls)
        transformer_pred = self.transformer_model.predict(urls)
        
        # Calculate agreement
        agreement = np.mean(xgb_pred == transformer_pred)
        disagreement = 1 - agreement
        
        # Find URLs where models disagree
        disagree_indices = np.where(xgb_pred != transformer_pred)[0]
        disagree_urls = [urls[i] for i in disagree_indices]
        
        return {
            'agreement_rate': agreement,
            'disagreement_rate': disagreement,
            'disagree_urls': disagree_urls,
            'xgboost_predictions': xgb_pred.tolist(),
            'transformer_predictions': transformer_pred.tolist()
        }
    
    def explain_prediction(self, url: str) -> Dict:
        """Explain ensemble prediction for a single URL."""
        if not self.is_trained:
            raise ValueError("Models must be trained before explanation")
        
        # Get individual model predictions
        xgb_proba = self.xgboost_model.predict_proba([url])[0, 1]
        transformer_proba = self.transformer_model.predict_proba([url])[0, 1]
        
        # Ensemble prediction
        ensemble_proba = (self.weights[0] * xgb_proba + 
                         self.weights[1] * transformer_proba)
        
        # Get explanations
        xgb_explanation = self.xgboost_model.explain_prediction(url)
        
        return {
            'url': url,
            'ensemble_probability': ensemble_proba,
            'xgboost_probability': xgb_proba,
            'transformer_probability': transformer_proba,
            'xgboost_explanation': xgb_explanation,
            'weights': self.weights,
            'prediction': 'Malicious' if ensemble_proba > 0.5 else 'Benign',
            'confidence': max(ensemble_proba, 1 - ensemble_proba)
        }
    
    def optimize_weights(self, urls: List[str], labels: List[int]) -> Dict:
        """Optimize ensemble weights using validation data."""
        if not self.is_trained:
            raise ValueError("Models must be trained before weight optimization")
        
        # Get individual model probabilities
        xgb_proba = self.xgboost_model.predict_proba(urls)[:, 1]
        transformer_proba = self.transformer_model.predict_proba(urls)[:, 1]
        
        y_true = np.array(labels)
        
        # Grid search for optimal weights
        best_score = 0
        best_weights = self.weights
        
        for w1 in np.arange(0.1, 1.0, 0.1):
            w2 = 1.0 - w1
            ensemble_proba = w1 * xgb_proba + w2 * transformer_proba
            score = roc_auc_score(y_true, ensemble_proba)
            
            if score > best_score:
                best_score = score
                best_weights = (w1, w2)
        
        # Update weights
        self.weights = best_weights
        
        return {
            'optimal_weights': best_weights,
            'optimal_score': best_score,
            'xgboost_weight': best_weights[0],
            'transformer_weight': best_weights[1]
        }
    
    def save_ensemble(self, filepath: str):
        """Save the ensemble model."""
        if not self.is_trained:
            raise ValueError("Models must be trained before saving")
        
        # Save individual models
        xgb_path = filepath.replace('.pkl', '_xgboost.pkl')
        transformer_path = filepath.replace('.pkl', '_transformer.pkl')
        
        self.xgboost_model.save_model(xgb_path)
        self.transformer_model.save_model(transformer_path)
        
        # Save ensemble configuration
        ensemble_data = {
            'weights': self.weights,
            'is_trained': self.is_trained,
            'xgboost_path': xgb_path,
            'transformer_path': transformer_path
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(ensemble_data, f)
    
    def load_ensemble(self, filepath: str):
        """Load the ensemble model."""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                ensemble_data = pickle.load(f)
            
            # Load individual models
            self.xgboost_model.load_model(ensemble_data['xgboost_path'])
            self.transformer_model.load_model(ensemble_data['transformer_path'])
            
            # Load ensemble configuration
            self.weights = ensemble_data['weights']
            self.is_trained = ensemble_data['is_trained']
        else:
            raise FileNotFoundError(f"Ensemble file not found: {filepath}")
