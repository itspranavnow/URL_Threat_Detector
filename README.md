# URL Threat Detector

A comprehensive machine learning-based URL threat detection system that combines feature-based and transformer-based models to classify URLs as benign or malicious.

## Features

- **Dual Model Approach**: XGBoost for feature-based classification and DistilBERT for transformer-based classification
- **Ensemble Prediction**: Combines predictions from both models for improved accuracy
- **Interactive Web Interface**: Streamlit app with single URL and batch processing capabilities
- **Feature Extraction**: Comprehensive URL feature engineering including lexical patterns, domain analysis, and NLP features
- **Sentiment Analysis**: Trust level assessment using keyword-based rules
- **Trend Analysis**: Time series forecasting of threat trends using Prophet
- **Synthetic Data Generation**: Automated generation of test URLs using Faker

## Project Structure

```
URL_Threat_Detector/
├── app.py                 # Main Streamlit application
├── data/
│   ├── sample_data.csv    # Sample labeled URL dataset
│   └── synthetic_data.csv # Generated synthetic data
├── models/
│   ├── feature_extractor.py
│   ├── xgboost_model.py
│   ├── transformer_model.py
│   └── ensemble_model.py
├── utils/
│   ├── data_loader.py
│   ├── url_processor.py
│   ├── sentiment_analyzer.py
│   └── trend_analyzer.py
├── requirements.txt
└── README.md
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd URL_Threat_Detector
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (required for text processing):
   ```python
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
   ```

## Usage

### Running the Application

1. **Start the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

### Using the Application

1. **Single URL Analysis**:
   - Enter a URL in the input box
   - Click "Analyze URL" to get threat detection results
   - View confidence scores and feature explanations

2. **Batch Processing**:
   - Upload a CSV file with URLs
   - Download results as a CSV file

3. **Trend Analysis**:
   - Upload time-stamped URL data
   - View threat trend forecasts

## Model Details

### Feature-Based Model (XGBoost)
- **Features**: URL length, special character count, domain information, lexical patterns
- **Training**: Uses gradient boosting for classification
- **Output**: Probability scores for benign/malicious classification

### Transformer Model (DistilBERT)
- **Input**: Tokenized URL text
- **Architecture**: Fine-tuned DistilBERT for binary classification
- **Output**: Probability scores for benign/malicious classification

### Ensemble Model
- **Method**: Average probability scores from both models
- **Threshold**: Configurable decision threshold (default: 0.5)

## Data Sources

The project includes:
- **Sample Dataset**: Curated dataset of labeled URLs
- **Synthetic Data**: Automatically generated test URLs
- **Public Datasets**: Integration with open-source URL datasets

## Configuration

Key parameters can be adjusted in the respective model files:
- Model hyperparameters
- Feature extraction parameters
- Ensemble weights
- Decision thresholds

## Performance

- **Accuracy**: Varies based on dataset quality and model tuning
- **Speed**: Feature-based model is faster, transformer model provides better accuracy
- **Memory**: Transformer model requires more memory for inference

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This tool is for educational and research purposes. Always verify results with additional security tools and professional analysis.
