import re
import tldextract
from urllib.parse import urlparse
from typing import Dict, List
import numpy as np

class URLProcessor:
    """Utility class for processing URLs and extracting features."""
    
    def __init__(self):
        # Suspicious patterns and keywords
        self.suspicious_patterns = [
            r'login', r'secure', r'verify', r'update', r'account',
            r'password', r'bank', r'paypal', r'credit', r'card',
            r'free', r'win', r'prize', r'click', r'download',
            r'virus', r'malware', r'phishing', r'scam', r'fake'
        ]
        
        self.suspicious_tlds = ['.xyz', '.top', '.tk', '.ml', '.ga', '.cf']
        self.suspicious_chars = ['@', '!', '#', '$', '%', '^', '&', '*', '(', ')']
    
    def extract_basic_features(self, url: str) -> Dict:
        """Extract basic features from URL."""
        features = {}
        
        # URL length
        features['url_length'] = len(url)
        
        # Protocol
        features['has_https'] = 1 if url.startswith('https://') else 0
        features['has_http'] = 1 if url.startswith('http://') else 0
        
        # Parse URL components
        parsed = urlparse(url)
        domain = parsed.netloc
        path = parsed.path
        query = parsed.query
        
        # Domain features
        features['domain_length'] = len(domain)
        features['path_length'] = len(path)
        features['query_length'] = len(query)
        
        # Special characters
        features['special_char_count'] = sum(1 for c in url if c in self.suspicious_chars)
        features['digit_count'] = sum(1 for c in url if c.isdigit())
        features['letter_count'] = sum(1 for c in url if c.isalpha())
        
        # Token counts
        features['token_count'] = len(url.split('/'))
        features['dot_count'] = url.count('.')
        features['hyphen_count'] = url.count('-')
        features['underscore_count'] = url.count('_')
        
        return features
    
    def extract_domain_features(self, url: str) -> Dict:
        """Extract domain-specific features."""
        features = {}
        
        try:
            extracted = tldextract.extract(url)
            
            # Domain components
            features['subdomain_count'] = len(extracted.subdomain.split('.')) if extracted.subdomain else 0
            features['domain_name_length'] = len(extracted.domain)
            features['suffix_length'] = len(extracted.suffix)
            
            # Suspicious TLD
            features['suspicious_tld'] = 1 if extracted.suffix in self.suspicious_tlds else 0
            
            # Domain entropy (randomness)
            domain_text = extracted.domain
            if domain_text:
                char_counts = {}
                for char in domain_text:
                    char_counts[char] = char_counts.get(char, 0) + 1
                
                entropy = 0
                for count in char_counts.values():
                    p = count / len(domain_text)
                    entropy -= p * np.log2(p)
                features['domain_entropy'] = entropy
            else:
                features['domain_entropy'] = 0
                
        except Exception:
            features['subdomain_count'] = 0
            features['domain_name_length'] = 0
            features['suffix_length'] = 0
            features['suspicious_tld'] = 0
            features['domain_entropy'] = 0
        
        return features
    
    def extract_lexical_features(self, url: str) -> Dict:
        """Extract lexical and pattern-based features."""
        features = {}
        
        # Suspicious pattern matching
        suspicious_count = 0
        for pattern in self.suspicious_patterns:
            if re.search(pattern, url.lower()):
                suspicious_count += 1
        
        features['suspicious_pattern_count'] = suspicious_count
        
        # URL structure features
        features['has_subdomain'] = 1 if url.count('.') > 1 else 0
        features['has_path'] = 1 if '/' in url.split('://', 1)[-1] else 0
        features['has_query'] = 1 if '?' in url else 0
        features['has_fragment'] = 1 if '#' in url else 0
        
        # IP address check
        features['is_ip_address'] = 1 if re.search(r'\d+\.\d+\.\d+\.\d+', url) else 0
        
        # Shortened URL check
        features['is_shortened'] = 1 if any(service in url.lower() for service in 
                                          ['bit.ly', 'tinyurl', 'goo.gl', 't.co']) else 0
        
        return features
    
    def extract_all_features(self, url: str) -> Dict:
        """Extract all features from URL."""
        features = {}
        
        # Combine all feature extraction methods
        features.update(self.extract_basic_features(url))
        features.update(self.extract_domain_features(url))
        features.update(self.extract_lexical_features(url))
        
        return features
    
    def tokenize_url(self, url: str) -> List[str]:
        """Tokenize URL for NLP processing."""
        # Remove protocol
        url_clean = url.split('://', 1)[-1] if '://' in url else url
        
        # Split by common separators
        tokens = re.split(r'[./?=&_-]', url_clean)
        
        # Filter out empty tokens and common words
        tokens = [token.lower() for token in tokens if token.strip()]
        
        return tokens
