import pandas as pd
import numpy as np
from typing import Tuple, List
import os

class DataLoader:
    """Utility class for loading and processing URL datasets."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        
    def load_sample_data(self) -> pd.DataFrame:
        """Load the sample dataset."""
        file_path = os.path.join(self.data_dir, "sample_data.csv")
        if os.path.exists(file_path):
            return pd.read_csv(file_path)
        else:
            raise FileNotFoundError(f"Sample data not found at {file_path}")
    
    def load_synthetic_data(self) -> pd.DataFrame:
        """Load synthetic data if available."""
        file_path = os.path.join(self.data_dir, "synthetic_data.csv")
        if os.path.exists(file_path):
            return pd.read_csv(file_path)
        else:
            return pd.DataFrame()
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into training and testing sets."""
        from sklearn.model_selection import train_test_split
        
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, 
            stratify=df['label'] if 'label' in df.columns else None
        )
        return train_df, test_df
    
    def validate_urls(self, urls: List[str]) -> List[str]:
        """Validate and clean URLs."""
        import re
        
        valid_urls = []
        for url in urls:
            # Basic URL validation
            if isinstance(url, str) and url.strip():
                # Add protocol if missing
                if not url.startswith(('http://', 'https://')):
                    url = 'https://' + url
                valid_urls.append(url.strip())
        
        return valid_urls
    
    def create_batch_dataframe(self, urls: List[str]) -> pd.DataFrame:
        """Create a DataFrame from a list of URLs for batch processing."""
        valid_urls = self.validate_urls(urls)
        return pd.DataFrame({'url': valid_urls})
