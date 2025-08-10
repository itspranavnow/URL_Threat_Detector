#!/usr/bin/env python3
"""
Setup script for URL Threat Detector
This script helps initialize the project and download required dependencies.
"""

import os
import sys
import subprocess
import importlib.util

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def install_requirements():
    """Install required packages."""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_nltk_data():
    """Download required NLTK data."""
    print("📚 Downloading NLTK data...")
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✅ NLTK data downloaded successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to download NLTK data: {e}")
        return False

def create_directories():
    """Create necessary directories."""
    print("📁 Creating directories...")
    directories = ['data', 'models', 'utils']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✅ Created directory: {directory}")
        else:
            print(f"✅ Directory already exists: {directory}")

def generate_sample_data():
    """Generate sample data for testing."""
    print("📊 Generating sample data...")
    try:
        # Import after requirements are installed
        from data.synthetic_data_generator import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator()
        
        # Generate basic dataset
        df = generator.generate_dataset(200, 200)
        generator.save_dataset(df, "synthetic_data.csv")
        
        # Generate time series data
        ts_df = generator.generate_time_series_data(30)
        generator.save_dataset(ts_df, "synthetic_timeseries_data.csv")
        
        print("✅ Sample data generated successfully")
        return True
    except Exception as e:
        print(f"❌ Failed to generate sample data: {e}")
        return False

def test_imports():
    """Test if all required modules can be imported."""
    print("🔍 Testing imports...")
    
    required_modules = [
        'streamlit', 'pandas', 'numpy', 'sklearn', 'xgboost',
        'transformers', 'torch', 'prophet', 'faker', 'tldextract',
        'requests', 'matplotlib', 'seaborn', 'plotly', 'nltk', 'textblob'
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError:
            print(f"❌ {module}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        return False
    
    print("✅ All imports successful")
    return True

def main():
    """Main setup function."""
    print("🚀 URL Threat Detector Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("\n❌ Setup failed during requirements installation")
        sys.exit(1)
    
    # Download NLTK data
    if not download_nltk_data():
        print("\n⚠️  NLTK data download failed, but continuing...")
    
    # Test imports
    if not test_imports():
        print("\n❌ Setup failed during import testing")
        sys.exit(1)
    
    # Generate sample data
    if not generate_sample_data():
        print("\n⚠️  Sample data generation failed, but continuing...")
    
    print("\n" + "=" * 50)
    print("✅ Setup completed successfully!")
    print("\n🎉 You can now run the application with:")
    print("   streamlit run app.py")
    print("\n📚 For more information, see the README.md file")

if __name__ == "__main__":
    main()
