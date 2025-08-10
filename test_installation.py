#!/usr/bin/env python3
"""
Test script for URL Threat Detector
This script tests all major components to ensure they work correctly.
"""

import sys
import os
import traceback

def test_imports():
    """Test if all required modules can be imported."""
    print("🔍 Testing imports...")
    
    try:
        import streamlit
        import pandas as pd
        import numpy as np
        from sklearn.model_selection import train_test_split
        import xgboost as xgb
        from transformers import DistilBertTokenizer
        import torch
        from prophet import Prophet
        from faker import Faker
        import tldextract
        import requests
        import matplotlib.pyplot as plt
        import seaborn as sns
        import plotly.express as px
        import nltk
        from textblob import TextBlob
        
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False

def test_utils():
    """Test utility modules."""
    print("\n🔧 Testing utility modules...")
    
    try:
        from utils.data_loader import DataLoader
        from utils.url_processor import URLProcessor
        from utils.sentiment_analyzer import SentimentAnalyzer
        from utils.trend_analyzer import TrendAnalyzer
        
        # Test URL processor
        processor = URLProcessor()
        test_url = "https://www.example.com/test?param=value"
        features = processor.extract_all_features(test_url)
        
        if len(features) > 0:
            print("✅ URL processor working")
        else:
            print("❌ URL processor failed")
            return False
        
        # Test sentiment analyzer
        analyzer = SentimentAnalyzer()
        sentiment = analyzer.analyze_url_sentiment(test_url)
        
        if 'trust_level' in sentiment:
            print("✅ Sentiment analyzer working")
        else:
            print("❌ Sentiment analyzer failed")
            return False
        
        return True
    except Exception as e:
        print(f"❌ Utils test failed: {e}")
        traceback.print_exc()
        return False

def test_models():
    """Test model modules."""
    print("\n🤖 Testing model modules...")
    
    try:
        from models.feature_extractor import FeatureExtractor
        from models.xgboost_model import XGBoostModel
        from models.transformer_model import TransformerModel
        from models.ensemble_model import EnsembleModel
        
        # Test feature extractor
        extractor = FeatureExtractor()
        test_urls = ["https://www.example.com", "http://malicious-site.com"]
        features = extractor.extract_all_features(test_urls, fit_scaler=True)
        
        if features.shape[0] == 2:
            print("✅ Feature extractor working")
        else:
            print("❌ Feature extractor failed")
            return False
        
        # Test XGBoost model initialization
        xgb_model = XGBoostModel()
        print("✅ XGBoost model initialized")
        
        # Test Transformer model initialization
        transformer_model = TransformerModel()
        print("✅ Transformer model initialized")
        
        # Test Ensemble model initialization
        ensemble_model = EnsembleModel()
        print("✅ Ensemble model initialized")
        
        return True
    except Exception as e:
        print(f"❌ Models test failed: {e}")
        traceback.print_exc()
        return False

def test_data_generation():
    """Test synthetic data generation."""
    print("\n📊 Testing data generation...")
    
    try:
        from data.synthetic_data_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator()
        
        # Generate small test dataset
        df = generator.generate_dataset(10, 10)
        
        if len(df) == 20 and 'url' in df.columns and 'label' in df.columns:
            print("✅ Data generation working")
            return True
        else:
            print("❌ Data generation failed")
            return False
    except Exception as e:
        print(f"❌ Data generation test failed: {e}")
        traceback.print_exc()
        return False

def test_sample_data():
    """Test if sample data exists and can be loaded."""
    print("\n📋 Testing sample data...")
    
    try:
        from utils.data_loader import DataLoader
        
        data_loader = DataLoader()
        
        # Check if sample data exists
        if os.path.exists("data/sample_data.csv"):
            df = data_loader.load_sample_data()
            print(f"✅ Sample data loaded: {len(df)} URLs")
            return True
        else:
            print("⚠️  Sample data not found")
            return False
    except Exception as e:
        print(f"❌ Sample data test failed: {e}")
        return False

def test_end_to_end():
    """Test end-to-end functionality."""
    print("\n🔄 Testing end-to-end functionality...")
    
    try:
        from utils.data_loader import DataLoader
        from models.ensemble_model import EnsembleModel
        
        # Load data
        data_loader = DataLoader()
        
        # Use sample data if available, otherwise generate synthetic
        if os.path.exists("data/sample_data.csv"):
            df = data_loader.load_sample_data()
        else:
            from data.synthetic_data_generator import SyntheticDataGenerator
            generator = SyntheticDataGenerator()
            df = generator.generate_dataset(50, 50)
        
        # Initialize and train ensemble model
        ensemble_model = EnsembleModel()
        
        # Train with small dataset for testing - ensure we have both classes
        urls = df['url'].tolist()[:40]  # Use more data
        labels = df['label'].tolist()[:40]
        
        # Ensure we have both classes
        if len(set(labels)) < 2:
            # If only one class, add some synthetic data
            from data.synthetic_data_generator import SyntheticDataGenerator
            generator = SyntheticDataGenerator()
            synthetic_df = generator.generate_dataset(10, 10)
            urls.extend(synthetic_df['url'].tolist())
            labels.extend(synthetic_df['label'].tolist())
        
        result = ensemble_model.train(
            urls, 
            labels,
            train_transformer=False  # Skip transformer for faster testing
        )
        
        # Check if XGBoost training was successful
        if 'xgboost' in result and result['xgboost']['status'] == 'success':
            print("✅ End-to-end test successful")
            return True
        else:
            print(f"❌ End-to-end test failed: {result}")
            return False
    except Exception as e:
        print(f"❌ End-to-end test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    print("🧪 URL Threat Detector - Installation Test")
    print("=" * 60)
    
    tests = [
        ("Imports", test_imports),
        ("Utility Modules", test_utils),
        ("Model Modules", test_models),
        ("Data Generation", test_data_generation),
        ("Sample Data", test_sample_data),
        ("End-to-End", test_end_to_end)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"❌ {test_name} test failed")
        except Exception as e:
            print(f"❌ {test_name} test failed with exception: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Installation is successful.")
        print("\n🚀 You can now run the application with:")
        print("   streamlit run app.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\n💡 Try running the setup script again:")
        print("   python setup.py")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
