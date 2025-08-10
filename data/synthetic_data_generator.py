import pandas as pd
import numpy as np
from faker import Faker
import random
from typing import List, Dict
import os

class SyntheticDataGenerator:
    """Generate synthetic URL data for testing and demonstration."""
    
    def __init__(self):
        self.fake = Faker()
        
        # Benign URL patterns
        self.benign_patterns = [
            "https://www.{domain}.com",
            "https://{domain}.org",
            "https://{domain}.net",
            "https://{domain}.edu",
            "https://{domain}.gov",
            "https://www.{domain}.com/{path}",
            "https://{domain}.org/{path}",
            "https://{subdomain}.{domain}.com",
            "https://www.{domain}.com/{path}?{param}={value}",
            "https://{domain}.com/{path}/{subpath}"
        ]
        
        # Malicious URL patterns
        self.malicious_patterns = [
            "http://{suspicious_domain}.xyz/{malicious_path}",
            "http://{suspicious_domain}.tk/{malicious_path}",
            "http://{suspicious_domain}.ml/{malicious_path}",
            "http://{suspicious_domain}.ga/{malicious_path}",
            "http://{suspicious_domain}.cf/{malicious_path}",
            "http://{suspicious_domain}.top/{malicious_path}",
            "http://{fake_bank}.com/{malicious_path}",
            "http://{fake_paypal}.com/{malicious_path}",
            "http://{fake_amazon}.com/{malicious_path}",
            "http://{suspicious_domain}.com/{malicious_path}?{malicious_param}={value}"
        ]
        
        # Suspicious domains
        self.suspicious_domains = [
            "malicious-site", "phishing-attempt", "suspicious-domain",
            "fake-login", "scam-site", "malware-download", "virus-site",
            "phishing-scam", "malware-site", "fake-bank-login",
            "malicious-ads", "virus-download", "malicious-content",
            "suspicious-link", "malicious-domain", "scam-website",
            "fake-login", "malware-distribution", "phishing-attack",
            "suspicious-url"
        ]
        
        # Malicious paths
        self.malicious_paths = [
            "fake-login", "secure-update", "verify-account", "security-check",
            "update.exe", "win-prize", "login", "click-here", "free-software",
            "account-verification", "download", "order-confirmation",
            "claim-reward", "security-alert", "urgent-action", "bank-verification",
            "free-trial", "password-reset", "account-locked", "download-now"
        ]
        
        # Malicious parameters
        self.malicious_params = [
            "id", "user", "account", "verify", "confirm", "action",
            "urgent", "security", "update", "login", "password"
        ]
    
    def generate_benign_urls(self, count: int = 100) -> List[str]:
        """Generate benign URLs."""
        urls = []
        
        for _ in range(count):
            pattern = random.choice(self.benign_patterns)
            
            # Generate random components
            domain = self.fake.domain_name()
            subdomain = self.fake.word()
            path = self.fake.uri_path()
            subpath = self.fake.word()
            param = self.fake.word()
            value = self.fake.word()
            
            # Format URL
            url = pattern.format(
                domain=domain,
                subdomain=subdomain,
                path=path,
                subpath=subpath,
                param=param,
                value=value
            )
            
            urls.append(url)
        
        return urls
    
    def generate_malicious_urls(self, count: int = 100) -> List[str]:
        """Generate malicious URLs."""
        urls = []
        
        for _ in range(count):
            pattern = random.choice(self.malicious_patterns)
            
            # Generate random components
            suspicious_domain = random.choice(self.suspicious_domains)
            malicious_path = random.choice(self.malicious_paths)
            fake_bank = f"fake-{self.fake.word()}-bank"
            fake_paypal = f"fake-{self.fake.word()}-paypal"
            fake_amazon = f"fake-{self.fake.word()}-amazon"
            malicious_param = random.choice(self.malicious_params)
            value = self.fake.word()
            
            # Format URL
            url = pattern.format(
                suspicious_domain=suspicious_domain,
                malicious_path=malicious_path,
                fake_bank=fake_bank,
                fake_paypal=fake_paypal,
                fake_amazon=fake_amazon,
                malicious_param=malicious_param,
                value=value
            )
            
            urls.append(url)
    
        return urls
    
    def generate_dataset(self, benign_count: int = 200, malicious_count: int = 200) -> pd.DataFrame:
        """Generate a complete dataset with both benign and malicious URLs."""
        # Generate URLs
        benign_urls = self.generate_benign_urls(benign_count)
        malicious_urls = self.generate_malicious_urls(malicious_count)
        
        # Create DataFrame
        data = []
        
        # Add benign URLs (label 0)
        for url in benign_urls:
            data.append({'url': url, 'label': 0})
        
        # Add malicious URLs (label 1)
        for url in malicious_urls:
            data.append({'url': url, 'label': 1})
        
        # Shuffle the data
        df = pd.DataFrame(data)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return df
    
    def generate_time_series_data(self, days: int = 30, 
                                 base_threat_rate: float = 0.3) -> pd.DataFrame:
        """Generate time series data with varying threat rates."""
        from datetime import datetime, timedelta
        
        data = []
        start_date = datetime.now() - timedelta(days=days)
        
        for i in range(days):
            current_date = start_date + timedelta(days=i)
            
            # Vary threat rate over time (add some seasonality)
            threat_rate = base_threat_rate + 0.1 * np.sin(2 * np.pi * i / 7)  # Weekly pattern
            threat_rate = max(0.1, min(0.9, threat_rate))  # Clamp between 0.1 and 0.9
            
            # Generate URLs for this day
            daily_count = random.randint(50, 150)
            malicious_count = int(daily_count * threat_rate)
            benign_count = daily_count - malicious_count
            
            # Generate URLs
            benign_urls = self.generate_benign_urls(benign_count)
            malicious_urls = self.generate_malicious_urls(malicious_count)
            
            # Add to data
            for url in benign_urls:
                data.append({
                    'url': url,
                    'label': 0,
                    'date': current_date.date()
                })
            
            for url in malicious_urls:
                data.append({
                    'url': url,
                    'label': 1,
                    'date': current_date.date()
                })
        
        return pd.DataFrame(data)
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "synthetic_data.csv"):
        """Save generated dataset to file."""
        filepath = os.path.join("data", filename)
        df.to_csv(filepath, index=False)
        print(f"Dataset saved to {filepath}")
        print(f"Total URLs: {len(df)}")
        print(f"Benign URLs: {len(df[df['label'] == 0])}")
        print(f"Malicious URLs: {len(df[df['label'] == 1])}")
    
    def generate_diverse_dataset(self, total_count: int = 1000) -> pd.DataFrame:
        """Generate a diverse dataset with various URL patterns."""
        # Different types of URLs with different threat levels
        url_types = {
            'legitimate_websites': {'count': int(total_count * 0.3), 'threat_level': 0.0},
            'suspicious_websites': {'count': int(total_count * 0.2), 'threat_level': 0.3},
            'phishing_websites': {'count': int(total_count * 0.25), 'threat_level': 0.8},
            'malware_websites': {'count': int(total_count * 0.25), 'threat_level': 0.9}
        }
        
        data = []
        
        for url_type, config in url_types.items():
            count = config['count']
            threat_level = config['threat_level']
            
            if threat_level < 0.5:
                # Generate mostly benign URLs
                urls = self.generate_benign_urls(count)
                for url in urls:
                    # Add some noise based on threat level
                    label = 1 if random.random() < threat_level else 0
                    data.append({'url': url, 'label': label, 'type': url_type})
            else:
                # Generate mostly malicious URLs
                urls = self.generate_malicious_urls(count)
                for url in urls:
                    # Add some noise based on threat level
                    label = 0 if random.random() < (1 - threat_level) else 1
                    data.append({'url': url, 'label': label, 'type': url_type})
        
        df = pd.DataFrame(data)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        return df

if __name__ == "__main__":
    # Example usage
    generator = SyntheticDataGenerator()
    
    # Generate basic dataset
    print("Generating basic dataset...")
    basic_df = generator.generate_dataset(200, 200)
    generator.save_dataset(basic_df, "synthetic_data.csv")
    
    # Generate time series dataset
    print("\nGenerating time series dataset...")
    ts_df = generator.generate_time_series_data(30)
    generator.save_dataset(ts_df, "synthetic_timeseries_data.csv")
    
    # Generate diverse dataset
    print("\nGenerating diverse dataset...")
    diverse_df = generator.generate_diverse_dataset(1000)
    generator.save_dataset(diverse_df, "synthetic_diverse_data.csv")
