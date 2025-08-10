import pandas as pd
import numpy as np
from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import pickle
import os

from utils.url_processor import URLProcessor

class FeatureExtractor:
    """Feature extraction for URL threat detection models."""
    
    def __init__(self, max_features: int = 1000):
        self.url_processor = URLProcessor()
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words='english'
        )
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def extract_handcrafted_features(self, urls: List[str]) -> pd.DataFrame:
        """Extract handcrafted features from URLs."""
        features_list = []
        
        for url in urls:
            features = self.url_processor.extract_all_features(url)
            features_list.append(features)
        
        return pd.DataFrame(features_list)
    
    def extract_text_features(self, urls: List[str]) -> np.ndarray:
        """Extract text-based features using TF-IDF."""
        # Tokenize URLs
        tokenized_urls = []
        for url in urls:
            tokens = self.url_processor.tokenize_url(url)
            tokenized_urls.append(' '.join(tokens))
        
        if not self.is_fitted:
            # Fit the vectorizer
            tfidf_features = self.tfidf_vectorizer.fit_transform(tokenized_urls)
            self.is_fitted = True
        else:
            # Transform using fitted vectorizer
            tfidf_features = self.tfidf_vectorizer.transform(tokenized_urls)
        
        return tfidf_features.toarray()
    
    def extract_all_features(self, urls: List[str], fit_scaler: bool = False) -> np.ndarray:
        """Extract all features (handcrafted + text) for model training."""
        # Extract handcrafted features
        handcrafted_features = self.extract_handcrafted_features(urls)
        
        # Extract text features
        text_features = self.extract_text_features(urls)
        
        # Combine features
        combined_features = np.hstack([handcrafted_features.values, text_features])
        
        # Scale features if requested
        if fit_scaler:
            combined_features = self.scaler.fit_transform(combined_features)
        elif self.is_fitted:
            combined_features = self.scaler.transform(combined_features)
        
        return combined_features
    
    def get_feature_names(self) -> List[str]:
        """Get names of all features."""
        # Handcrafted feature names
        handcrafted_names = [
            'url_length', 'has_https', 'has_http', 'domain_length', 'path_length',
            'query_length', 'special_char_count', 'digit_count', 'letter_count',
            'token_count', 'dot_count', 'hyphen_count', 'underscore_count',
            'subdomain_count', 'domain_name_length', 'suffix_length', 'suspicious_tld',
            'domain_entropy', 'suspicious_pattern_count', 'has_subdomain', 'has_path',
            'has_query', 'has_fragment', 'is_ip_address', 'is_shortened'
        ]
        
        # Text feature names
        if self.is_fitted:
            text_names = [f'tfidf_{i}' for i in range(self.tfidf_vectorizer.get_feature_names_out().shape[0])]
        else:
            text_names = []
        
        return handcrafted_names + text_names
    
    def get_important_features(self, model, top_n: int = 10) -> List[Dict]:
        """Get top important features from a trained model."""
        if not hasattr(model, 'feature_importances_'):
            return []
        
        feature_names = self.get_feature_names()
        importances = model.feature_importances_
        
        # Create list of (feature_name, importance) tuples
        feature_importance = list(zip(feature_names, importances))
        
        # Sort by importance
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        # Return top N features
        return [
            {'name': name, 'importance': importance}
            for name, importance in feature_importance[:top_n]
        ]
    
    def save_model(self, filepath: str):
        """Save the fitted feature extractor."""
        model_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath: str):
        """Load a fitted feature extractor."""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.tfidf_vectorizer = model_data['tfidf_vectorizer']
            self.scaler = model_data['scaler']
            self.is_fitted = model_data['is_fitted']
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")
    
    def explain_prediction(self, url: str, model, top_features: int = 5) -> Dict:
        """Explain model prediction for a single URL."""
        # Extract features for the URL
        features = self.extract_all_features([url])
        
        # Get feature names
        feature_names = self.get_feature_names()
        
        # Get feature importance if available
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            importances = np.ones(len(feature_names))
        
        # Calculate feature contributions
        feature_contributions = []
        for i, (name, value, importance) in enumerate(zip(feature_names, features[0], importances)):
            contribution = value * importance
            feature_contributions.append({
                'name': name,
                'value': value,
                'importance': importance,
                'contribution': contribution
            })
        
        # Sort by absolute contribution
        feature_contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
        
        return {
            'url': url,
            'top_features': feature_contributions[:top_features],
            'all_features': feature_contributions
        }
