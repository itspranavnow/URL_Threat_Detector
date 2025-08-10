#!/usr/bin/env python3
"""
Simple test script for URL Threat Detector
"""

import sys
import os

def test_basic_functionality():
    """Test basic functionality without complex training."""
    print("🧪 Simple URL Threat Detector Test")
    print("=" * 50)
    
    try:
        # Test imports
        print("🔍 Testing imports...")
        from utils.url_processor import URLProcessor
        from utils.sentiment_analyzer import SentimentAnalyzer
        from models.feature_extractor import FeatureExtractor
        print("✅ All imports successful")
        
        # Test URL processing
        print("\n🔧 Testing URL processing...")
        processor = URLProcessor()
        test_url = "https://example.com/path?param=value"
        features = processor.extract_all_features(test_url)
        print(f"✅ URL processing successful - extracted {len(features)} features")
        
        # Test sentiment analysis
        print("\n😊 Testing sentiment analysis...")
        analyzer = SentimentAnalyzer()
        sentiment = analyzer.analyze_url_sentiment(test_url)
        print(f"✅ Sentiment analysis successful - trust level: {sentiment['trust_level']}")
        
        # Test feature extraction
        print("\n🔍 Testing feature extraction...")
        extractor = FeatureExtractor()
        # Use fit_scaler=True to fit the scaler with the test data
        features = extractor.extract_all_features([test_url], fit_scaler=True)
        print(f"✅ Feature extraction successful - {features.shape[1]} features")
        
        # Test data generation
        print("\n📊 Testing data generation...")
        from data.synthetic_data_generator import SyntheticDataGenerator
        generator = SyntheticDataGenerator()
        df = generator.generate_dataset(5, 5)
        print(f"✅ Data generation successful - {len(df)} URLs created")
        
        print("\n" + "=" * 50)
        print("🎉 All basic functionality tests passed!")
        print("\n🚀 The URL Threat Detector is ready to use!")
        print("   Run: streamlit run app.py")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_functionality()
    sys.exit(0 if success else 1)
