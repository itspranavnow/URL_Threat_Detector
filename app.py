import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import DataLoader
from utils.url_processor import URLProcessor
from utils.sentiment_analyzer import SentimentAnalyzer
from utils.trend_analyzer import TrendAnalyzer
from models.ensemble_model import EnsembleModel
from data.synthetic_data_generator import SyntheticDataGenerator

# Page configuration
st.set_page_config(
    page_title="URL Threat Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'ensemble_model' not in st.session_state:
    st.session_state.ensemble_model = None
if 'is_trained' not in st.session_state:
    st.session_state.is_trained = False
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

def main():
    # Header
    st.markdown('<h1 class="main-header">🛡️ URL Threat Detector</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        page = st.selectbox(
            "Choose a page:",
            ["🏠 Home", "🔍 Single URL Analysis", "📊 Batch Analysis", 
             "📈 Trend Analysis", "🤖 Model Training", "📋 Data Management"]
        )
        
        st.header("Model Status")
        if st.session_state.is_trained:
            st.success("✅ Model Trained")
        else:
            st.warning("⚠️ Model Not Trained")
        
        st.header("Quick Actions")
        if st.button("🔄 Train Model"):
            train_model()
        
        if st.button("📊 Generate Sample Data"):
            generate_sample_data()
    
    # Page routing
    if page == "🏠 Home":
        show_home_page()
    elif page == "🔍 Single URL Analysis":
        show_single_analysis_page()
    elif page == "📊 Batch Analysis":
        show_batch_analysis_page()
    elif page == "📈 Trend Analysis":
        show_trend_analysis_page()
    elif page == "🤖 Model Training":
        show_model_training_page()
    elif page == "📋 Data Management":
        show_data_management_page()

def show_home_page():
    """Display the home page with overview and statistics."""
    st.header("Welcome to URL Threat Detector")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 What is URL Threat Detection?
        
        URL threat detection is a machine learning system that analyzes URLs to identify 
        potential security threats such as:
        
        - **Phishing websites** that steal credentials
        - **Malware distribution** sites
        - **Scam websites** that trick users
        - **Suspicious domains** with malicious intent
        
        ### 🔧 How it Works
        
        Our system uses a dual-model approach:
        1. **XGBoost Model**: Analyzes handcrafted features (URL length, domain info, etc.)
        2. **Transformer Model**: Uses DistilBERT to understand URL text patterns
        3. **Ensemble**: Combines both models for improved accuracy
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Key Features
        
        **Real-time Analysis**: Instant URL threat assessment 
        **Batch Processing**: Analyze multiple URLs at once 
        **Sentiment Analysis**: Trust level assessment 
        **Trend Forecasting**: Predict future threat patterns 
        **Explainable AI**: Understand why URLs are flagged 
        **Synthetic Data**: Generate test datasets 
        
        ### 🚀 Getting Started
        
        1. **Train the Model**: Use the sidebar to train the ensemble model
        2. **Single Analysis**: Test individual URLs for threats
        3. **Batch Analysis**: Upload CSV files for bulk processing
        4. **Trend Analysis**: Monitor threat patterns over time
        """)
    
    # Statistics
    st.header("📈 System Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total URLs Analyzed", len(st.session_state.analysis_history))
    
    with col2:
        if st.session_state.analysis_history:
            malicious_count = sum(1 for analysis in st.session_state.analysis_history 
                                if analysis.get('prediction') == 'Malicious')
            st.metric("Malicious URLs Detected", malicious_count)
        else:
            st.metric("Malicious URLs Detected", 0)
    
    with col3:
        if st.session_state.is_trained:
            st.metric("Model Status", "Trained")
        else:
            st.metric("Model Status", "Not Trained")
    
    with col4:
        st.metric("System Version", "1.0.0")

def show_single_analysis_page():
    """Display the single URL analysis page."""
    st.header("🔍 Single URL Analysis")
    
    # URL input
    url = st.text_input("Enter URL to analyze:", placeholder="https://example.com")
    
    if st.button("🔍 Analyze URL", type="primary"):
        if url:
            with st.spinner("Analyzing URL..."):
                result = analyze_single_url(url)
                display_analysis_result(result)
        else:
            st.error("Please enter a URL to analyze.")
    
    # Analysis history
    if st.session_state.analysis_history:
        st.header("📋 Recent Analysis History")
        
        # Create DataFrame for display
        history_df = pd.DataFrame(st.session_state.analysis_history)
        st.dataframe(history_df[['url', 'prediction', 'confidence', 'timestamp']], 
                    use_container_width=True)

def show_batch_analysis_page():
    """Display the batch analysis page."""
    st.header("📊 Batch URL Analysis")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV file with URLs:", 
        type=['csv'],
        help="CSV should have a 'url' column"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            if 'url' not in df.columns:
                st.error("CSV file must contain a 'url' column.")
                return
            
            st.success(f"✅ Loaded {len(df)} URLs from file")
            
            # Display sample
            st.subheader("📋 Sample URLs")
            st.dataframe(df.head(), use_container_width=True)
            
            if st.button("🔍 Analyze All URLs", type="primary"):
                with st.spinner("Analyzing URLs..."):
                    results = analyze_batch_urls(df['url'].tolist())
                    display_batch_results(results, df)
        
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")

def show_trend_analysis_page():
    """Display the trend analysis page."""
    st.header("📈 Threat Trend Analysis")
    
    # File upload for time series data
    uploaded_file = st.file_uploader(
        "Upload time series CSV file:", 
        type=['csv'],
        help="CSV should have 'url', 'label', and 'date' columns"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            required_columns = ['url', 'label', 'date']
            if not all(col in df.columns for col in required_columns):
                st.error("CSV file must contain 'url', 'label', and 'date' columns.")
                return
            
            st.success(f"✅ Loaded {len(df)} records from file")
            
            # Prepare data for Prophet
            trend_analyzer = TrendAnalyzer()
            prophet_data = trend_analyzer.prepare_data_for_prophet(df)
            
            # Train Prophet model
            if st.button("📊 Generate Trend Forecast", type="primary"):
                with st.spinner("Training trend model..."):
                    result = trend_analyzer.train_prophet_model(prophet_data)
                    
                    if result['status'] == 'success':
                        # Display forecast
                        fig = trend_analyzer.create_trend_plot(prophet_data)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Display insights
                        st.subheader("💡 Trend Insights")
                        insights = trend_analyzer.generate_insights()
                        for insight in insights:
                            st.info(insight)
                        
                        # Display summary
                        summary = trend_analyzer.get_forecast_summary()
                        st.subheader("📊 Forecast Summary")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Recent Avg Threat %", f"{summary['recent_avg_threat']:.1f}%")
                        
                        with col2:
                            st.metric("Future Avg Threat %", f"{summary['future_avg_threat']:.1f}%")
                        
                        with col3:
                            st.metric("Trend Direction", summary['trend_direction'].title())
                    else:
                        st.error(f"Error training trend model: {result['error']}")
        
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")

def show_model_training_page():
    """Display the model training page."""
    st.header("🤖 Model Training")
    
    # Training options
    st.subheader("📋 Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        train_transformer = st.checkbox("Train Transformer Model", value=True)
        epochs = st.slider("Transformer Epochs", 1, 10, 3)
        batch_size = st.selectbox("Batch Size", [8, 16, 32], index=1)
    
    with col2:
        xgb_estimators = st.slider("XGBoost Estimators", 50, 300, 100)
        validation_split = st.slider("Validation Split", 0.1, 0.3, 0.2, 0.05)
    
    # Dataset selection
    st.subheader("📊 Dataset Selection")
    
    data_loader = DataLoader()
    
    # Check available datasets
    available_datasets = []
    if os.path.exists("data/sample_data.csv"):
        available_datasets.append("Sample Data")
    if os.path.exists("data/synthetic_data.csv"):
        available_datasets.append("Synthetic Data")
    
    if available_datasets:
        selected_dataset = st.selectbox("Choose dataset:", available_datasets)
        
        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Training models..."):
                train_model_with_config(
                    selected_dataset, train_transformer, epochs, 
                    batch_size, xgb_estimators, validation_split
                )
    else:
        st.warning("No datasets found. Please generate sample data first.")
        
        if st.button("📊 Generate Sample Data"):
            generate_sample_data()

def show_data_management_page():
    """Display the data management page."""
    st.header("📋 Data Management")
    
    # Generate synthetic data
    st.subheader("🔧 Generate Synthetic Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        benign_count = st.number_input("Benign URLs", 50, 500, 200)
        malicious_count = st.number_input("Malicious URLs", 50, 500, 200)
    
    with col2:
        if st.button("📊 Generate Basic Dataset"):
            with st.spinner("Generating dataset..."):
                generator = SyntheticDataGenerator()
                df = generator.generate_dataset(benign_count, malicious_count)
                generator.save_dataset(df, "synthetic_data.csv")
                st.success(f"✅ Generated {len(df)} URLs")
    
    # Time series data
    st.subheader("📈 Generate Time Series Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        days = st.number_input("Number of Days", 7, 90, 30)
        threat_rate = st.slider("Base Threat Rate", 0.1, 0.9, 0.3, 0.1)
    
    with col2:
        if st.button("📊 Generate Time Series Data"):
            with st.spinner("Generating time series data..."):
                generator = SyntheticDataGenerator()
                df = generator.generate_time_series_data(days, threat_rate)
                generator.save_dataset(df, "synthetic_timeseries_data.csv")
                st.success(f"✅ Generated {len(df)} records over {days} days")
    
    # Dataset information
    st.subheader("📊 Available Datasets")
    
    datasets_info = []
    
    for filename in os.listdir("data"):
        if filename.endswith(".csv"):
            filepath = os.path.join("data", filename)
            df = pd.read_csv(filepath)
            
            info = {
                "Dataset": filename,
                "Total URLs": len(df),
                "Benign": len(df[df['label'] == 0]) if 'label' in df.columns else "N/A",
                "Malicious": len(df[df['label'] == 1]) if 'label' in df.columns else "N/A",
                "Size": f"{os.path.getsize(filepath) / 1024:.1f} KB"
            }
            datasets_info.append(info)
    
    if datasets_info:
        st.dataframe(pd.DataFrame(datasets_info), use_container_width=True)
    else:
        st.info("No datasets found in the data directory.")

def analyze_single_url(url: str) -> dict:
    """Analyze a single URL and return results."""
    try:
        # Initialize components
        url_processor = URLProcessor()
        sentiment_analyzer = SentimentAnalyzer()
        
        # Extract features
        features = url_processor.extract_all_features(url)
        
        # Sentiment analysis
        sentiment = sentiment_analyzer.analyze_url_sentiment(url)
        
        # Model prediction (if available)
        prediction = "Unknown"
        confidence = 0.0
        model_explanation = None
        
        if st.session_state.is_trained and st.session_state.ensemble_model:
            ensemble_result = st.session_state.ensemble_model.explain_prediction(url)
            prediction = ensemble_result['prediction']
            confidence = ensemble_result['confidence']
            model_explanation = ensemble_result
        
        # Create result
        result = {
            'url': url,
            'prediction': prediction,
            'confidence': confidence,
            'sentiment': sentiment,
            'features': features,
            'model_explanation': model_explanation,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Add to history
        st.session_state.analysis_history.append(result)
        
        return result
    
    except Exception as e:
        return {
            'url': url,
            'prediction': 'Error',
            'confidence': 0.0,
            'error': str(e),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

def analyze_batch_urls(urls: list) -> list:
    """Analyze a batch of URLs."""
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, url in enumerate(urls):
        status_text.text(f"Analyzing URL {i+1}/{len(urls)}: {url[:50]}...")
        
        result = analyze_single_url(url)
        results.append(result)
        
        progress_bar.progress((i + 1) / len(urls))
    
    status_text.text("Analysis complete!")
    return results

def display_analysis_result(result: dict):
    """Display analysis results."""
    if 'error' in result:
        st.error(f"Analysis failed: {result['error']}")
        return
    
    # Main result
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if result['prediction'] == 'Malicious':
            st.error("🚨 MALICIOUS")
        elif result['prediction'] == 'Benign':
            st.success("✅ BENIGN")
        else:
            st.warning("⚠️ UNKNOWN")
    
    with col2:
        st.metric("Confidence", f"{result['confidence']:.1%}")
    
    with col3:
        st.metric("Trust Level", result['sentiment']['trust_level'])
    
    # Detailed analysis
    st.subheader("📊 Detailed Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🔍 Sentiment Analysis**")
        sentiment = result['sentiment']
        
        st.metric("Trust Score", f"{sentiment['trust_score']:.1f}")
        st.metric("Distrust Score", f"{sentiment['distrust_score']:.1f}")
        st.metric("Sentiment Score", f"{sentiment['sentiment_score']:.1f}")
        
        # Indicators
        if sentiment['indicators']['trust_indicators']:
            st.success(f"✅ Trust indicators: {', '.join(sentiment['indicators']['trust_indicators'])}")
        
        if sentiment['indicators']['distrust_indicators']:
            st.error(f"❌ Distrust indicators: {', '.join(sentiment['indicators']['distrust_indicators'])}")
    
    with col2:
        st.markdown("**🔧 Key Features**")
        features = result['features']
        
        # Display top features
        feature_items = [
            f"URL Length: {features['url_length']}",
            f"Domain Length: {features['domain_length']}",
            f"Special Chars: {features['special_char_count']}",
            f"Suspicious Patterns: {features['suspicious_pattern_count']}",
            f"Has HTTPS: {'Yes' if features['has_https'] else 'No'}",
            f"Suspicious TLD: {'Yes' if features['suspicious_tld'] else 'No'}"
        ]
        
        for item in feature_items:
            st.text(item)
    
    # Model explanation (if available)
    if result['model_explanation']:
        st.subheader("🤖 Model Explanation")
        
        explanation = result['model_explanation']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("XGBoost Probability", f"{explanation['xgboost_probability']:.1%}")
            st.metric("Transformer Probability", f"{explanation['transformer_probability']:.1%}")
        
        with col2:
            st.metric("Ensemble Probability", f"{explanation['ensemble_probability']:.1%}")
            st.metric("Ensemble Weights", f"XGB: {explanation['weights'][0]:.1f}, BERT: {explanation['weights'][1]:.1f}")

def display_batch_results(results: list, original_df: pd.DataFrame):
    """Display batch analysis results."""
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Add results to original DataFrame
    original_df['prediction'] = results_df['prediction']
    original_df['confidence'] = results_df['confidence']
    original_df['trust_level'] = [r['sentiment']['trust_level'] for r in results]
    
    # Display summary
    st.subheader("📊 Analysis Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total URLs", len(results))
    
    with col2:
        malicious_count = sum(1 for r in results if r['prediction'] == 'Malicious')
        st.metric("Malicious", malicious_count)
    
    with col3:
        benign_count = sum(1 for r in results if r['prediction'] == 'Benign')
        st.metric("Benign", benign_count)
    
    with col4:
        avg_confidence = np.mean([r['confidence'] for r in results])
        st.metric("Avg Confidence", f"{avg_confidence:.1%}")
    
    # Display results table
    st.subheader("📋 Results Table")
    st.dataframe(original_df, use_container_width=True)
    
    # Download results
    csv = original_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results",
        data=csv,
        file_name=f"url_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
    
    # Visualizations
    st.subheader("📈 Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Prediction distribution
        pred_counts = original_df['prediction'].value_counts()
        fig = px.pie(values=pred_counts.values, names=pred_counts.index, title="Prediction Distribution")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Confidence distribution
        fig = px.histogram(original_df, x='confidence', title="Confidence Distribution")
        st.plotly_chart(fig, use_container_width=True)

def train_model():
    """Train the ensemble model."""
    try:
        # Load data
        data_loader = DataLoader()
        df = data_loader.load_sample_data()
        
        # Initialize ensemble model
        ensemble_model = EnsembleModel()
        
        # Train model
        with st.spinner("Training ensemble model..."):
            result = ensemble_model.train(df['url'].tolist(), df['label'].tolist())
        
        # Check if XGBoost training was successful
        if 'xgboost' in result and result['xgboost']['status'] == 'success':
            st.session_state.ensemble_model = ensemble_model
            st.session_state.is_trained = True
            st.success("✅ Model trained successfully!")
            
            # Display training results
            if 'ensemble' in result:
                metrics = result['ensemble']
                st.metric("Ensemble Accuracy", f"{metrics['ensemble_accuracy']:.1%}")
                st.metric("Ensemble ROC AUC", f"{metrics['ensemble_roc_auc']:.3f}")
        else:
            st.error(f"❌ Training failed: {result}")
    
    except Exception as e:
        st.error(f"❌ Error training model: {str(e)}")

def train_model_with_config(dataset_name: str, train_transformer: bool, 
                           epochs: int, batch_size: int, xgb_estimators: int, 
                           validation_split: float):
    """Train model with specific configuration."""
    try:
        # Load data
        data_loader = DataLoader()
        
        if dataset_name == "Sample Data":
            df = data_loader.load_sample_data()
        elif dataset_name == "Synthetic Data":
            df = data_loader.load_synthetic_data()
        else:
            st.error("Invalid dataset selection")
            return
        
        # Initialize ensemble model
        ensemble_model = EnsembleModel()
        
        # Train model
        with st.spinner("Training ensemble model..."):
            result = ensemble_model.train(
                df['url'].tolist(), 
                df['label'].tolist(),
                train_transformer=train_transformer
            )
        
        # Check if XGBoost training was successful
        if 'xgboost' in result and result['xgboost']['status'] == 'success':
            st.session_state.ensemble_model = ensemble_model
            st.session_state.is_trained = True
            st.success("✅ Model trained successfully!")
            
            # Display detailed results
            st.subheader("📊 Training Results")
            
            if 'ensemble' in result:
                metrics = result['ensemble']
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Ensemble Accuracy", f"{metrics['ensemble_accuracy']:.1%}")
                    st.metric("Ensemble ROC AUC", f"{metrics['ensemble_roc_auc']:.3f}")
                
                with col2:
                    st.metric("XGBoost Accuracy", f"{metrics['xgboost_accuracy']:.1%}")
                
                with col3:
                    st.metric("Transformer Accuracy", f"{metrics['transformer_accuracy']:.1%}")
            
            # Model agreement analysis
            agreement = ensemble_model.get_model_agreement(df['url'].tolist())
            st.metric("Model Agreement Rate", f"{agreement['agreement_rate']:.1%}")
            
        else:
            st.error(f"❌ Training failed: {result}")
    
    except Exception as e:
        st.error(f"❌ Error training model: {str(e)}")

def generate_sample_data():
    """Generate sample data for training."""
    try:
        with st.spinner("Generating sample data..."):
            generator = SyntheticDataGenerator()
            
            # Generate basic dataset
            df = generator.generate_dataset(200, 200)
            generator.save_dataset(df, "synthetic_data.csv")
            
            # Generate time series data
            ts_df = generator.generate_time_series_data(30)
            generator.save_dataset(ts_df, "synthetic_timeseries_data.csv")
            
        st.success("✅ Sample data generated successfully!")
        st.info(f"📊 Generated {len(df)} URLs for training")
        st.info(f"📈 Generated {len(ts_df)} time series records")
    
    except Exception as e:
        st.error(f"❌ Error generating sample data: {str(e)}")

if __name__ == "__main__":
    main()
