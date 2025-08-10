import re
from typing import Dict, Tuple
from textblob import TextBlob

class SentimentAnalyzer:
    """Utility class for analyzing URL sentiment and trust levels."""
    
    def __init__(self):
        # Trust indicators
        self.trust_keywords = [
            'secure', 'safe', 'official', 'verified', 'trusted',
            'certified', 'authentic', 'legitimate', 'reliable'
        ]
        
        # Distrust indicators
        self.distrust_keywords = [
            'fake', 'scam', 'phishing', 'malware', 'virus',
            'suspicious', 'dangerous', 'harmful', 'malicious',
            'fraud', 'deceptive', 'illegal', 'unauthorized'
        ]
        
        # Suspicious patterns
        self.suspicious_patterns = [
            r'urgent', r'action required', r'immediate',
            r'account suspended', r'verify now', r'click here',
            r'limited time', r'exclusive offer', r'free money'
        ]
    
    def analyze_url_sentiment(self, url: str) -> Dict:
        """Analyze sentiment and trust level of URL."""
        # Extract domain and path for analysis
        url_lower = url.lower()
        
        # Calculate trust scores
        trust_score = self._calculate_trust_score(url_lower)
        distrust_score = self._calculate_distrust_score(url_lower)
        
        # Calculate overall sentiment
        sentiment_score = trust_score - distrust_score
        
        # Determine trust level
        trust_level = self._determine_trust_level(sentiment_score)
        
        # Extract key indicators
        indicators = self._extract_indicators(url_lower)
        
        return {
            'trust_score': trust_score,
            'distrust_score': distrust_score,
            'sentiment_score': sentiment_score,
            'trust_level': trust_level,
            'indicators': indicators
        }
    
    def _calculate_trust_score(self, url: str) -> float:
        """Calculate trust score based on positive indicators."""
        score = 0.0
        
        # Count trust keywords
        for keyword in self.trust_keywords:
            if keyword in url:
                score += 1.0
        
        # Bonus for HTTPS
        if 'https://' in url:
            score += 2.0
        
        # Bonus for well-known domains
        well_known_domains = [
            'google.com', 'facebook.com', 'amazon.com', 'microsoft.com',
            'apple.com', 'github.com', 'wikipedia.org', 'youtube.com'
        ]
        
        for domain in well_known_domains:
            if domain in url:
                score += 3.0
                break
        
        return score
    
    def _calculate_distrust_score(self, url: str) -> float:
        """Calculate distrust score based on negative indicators."""
        score = 0.0
        
        # Count distrust keywords
        for keyword in self.distrust_keywords:
            if keyword in url:
                score += 2.0
        
        # Count suspicious patterns
        for pattern in self.suspicious_patterns:
            if re.search(pattern, url):
                score += 1.5
        
        # Penalty for HTTP (non-secure)
        if 'http://' in url and 'https://' not in url:
            score += 1.0
        
        # Penalty for suspicious TLDs
        suspicious_tlds = ['.xyz', '.top', '.tk', '.ml', '.ga', '.cf']
        for tld in suspicious_tlds:
            if tld in url:
                score += 2.0
        
        return score
    
    def _determine_trust_level(self, sentiment_score: float) -> str:
        """Determine trust level based on sentiment score."""
        if sentiment_score >= 3.0:
            return "High Trust"
        elif sentiment_score >= 0.0:
            return "Medium Trust"
        elif sentiment_score >= -2.0:
            return "Low Trust"
        else:
            return "Suspicious"
    
    def _extract_indicators(self, url: str) -> Dict:
        """Extract specific indicators from URL."""
        indicators = {
            'trust_indicators': [],
            'distrust_indicators': [],
            'suspicious_patterns': []
        }
        
        # Find trust indicators
        for keyword in self.trust_keywords:
            if keyword in url:
                indicators['trust_indicators'].append(keyword)
        
        # Find distrust indicators
        for keyword in self.distrust_keywords:
            if keyword in url:
                indicators['distrust_indicators'].append(keyword)
        
        # Find suspicious patterns
        for pattern in self.suspicious_patterns:
            if re.search(pattern, url):
                indicators['suspicious_patterns'].append(pattern)
        
        return indicators
    
    def get_sentiment_explanation(self, analysis: Dict) -> str:
        """Generate human-readable explanation of sentiment analysis."""
        trust_level = analysis['trust_level']
        indicators = analysis['indicators']
        
        explanation = f"Trust Level: {trust_level}\n\n"
        
        if indicators['trust_indicators']:
            explanation += f"Positive indicators: {', '.join(indicators['trust_indicators'])}\n"
        
        if indicators['distrust_indicators']:
            explanation += f"Negative indicators: {', '.join(indicators['distrust_indicators'])}\n"
        
        if indicators['suspicious_patterns']:
            explanation += f"Suspicious patterns: {', '.join(indicators['suspicious_patterns'])}\n"
        
        return explanation
