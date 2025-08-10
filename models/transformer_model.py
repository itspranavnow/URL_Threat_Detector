import torch
import torch.nn as nn
from transformers import DistilBertTokenizer, DistilBertModel
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
import os

class URLDataset(Dataset):
    """Custom dataset for URL classification."""
    
    def __init__(self, urls: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.urls = urls
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.urls)
    
    def __getitem__(self, idx):
        url = str(self.urls[idx])
        label = self.labels[idx]
        
        # Tokenize URL
        encoding = self.tokenizer(
            url,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

class DistilBERTClassifier(nn.Module):
    """DistilBERT-based classifier for URL threat detection."""
    
    def __init__(self, model_name: str = 'distilbert-base-uncased', num_classes: int = 2):
        super(DistilBERTClassifier, self).__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

class TransformerModel:
    """Transformer-based model for URL threat detection."""
    
    def __init__(self, model_name: str = 'distilbert-base-uncased', max_length: int = 128):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_trained = False
        
    def train(self, urls: List[str], labels: List[int], 
              batch_size: int = 16, epochs: int = 3, 
              learning_rate: float = 2e-5) -> Dict:
        """Train the transformer model."""
        try:
            # Create dataset
            dataset = URLDataset(urls, labels, self.tokenizer, self.max_length)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Initialize model
            self.model = DistilBERTClassifier(self.model_name)
            self.model.to(self.device)
            
            # Setup training
            optimizer = AdamW(self.model.parameters(), lr=learning_rate)
            criterion = nn.CrossEntropyLoss()
            
            # Training loop
            self.model.train()
            total_loss = 0
            
            for epoch in range(epochs):
                epoch_loss = 0
                for batch in dataloader:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['label'].to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                
                total_loss += epoch_loss
                print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(dataloader):.4f}")
            
            self.is_trained = True
            
            # Evaluate on training data
            train_metrics = self.evaluate(urls, labels)
            
            return {
                'status': 'success',
                'total_loss': total_loss,
                'epochs': epochs,
                'train_metrics': train_metrics
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def predict(self, urls: List[str]) -> np.ndarray:
        """Predict threat labels for URLs."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for url in urls:
                # Tokenize URL
                encoding = self.tokenizer(
                    url,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                # Get prediction
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                _, predicted = torch.max(outputs, 1)
                predictions.append(predicted.item())
        
        return np.array(predictions)
    
    def predict_proba(self, urls: List[str]) -> np.ndarray:
        """Predict threat probabilities for URLs."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        probabilities = []
        
        with torch.no_grad():
            for url in urls:
                # Tokenize URL
                encoding = self.tokenizer(
                    url,
                    truncation=True,
                    padding='max_length',
                    max_length=self.max_length,
                    return_tensors='pt'
                )
                
                input_ids = encoding['input_ids'].to(self.device)
                attention_mask = encoding['attention_mask'].to(self.device)
                
                # Get probabilities
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs, dim=1)
                probabilities.append(probs.cpu().numpy()[0])
        
        return np.array(probabilities)
    
    def evaluate(self, urls: List[str], labels: List[int]) -> Dict:
        """Evaluate model performance on test data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        y_pred = self.predict(urls)
        y_pred_proba = self.predict_proba(urls)[:, 1]  # Probability of malicious class
        y_true = np.array(labels)
        
        # Calculate metrics
        accuracy = np.mean(y_pred == y_true)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist()
        }
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'max_length': self.max_length,
            'is_trained': self.is_trained
        }
        
        torch.save(model_data, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        if os.path.exists(filepath):
            model_data = torch.load(filepath, map_location=self.device)
            
            self.model_name = model_data['model_name']
            self.max_length = model_data['max_length']
            self.is_trained = model_data['is_trained']
            
            # Reinitialize model and load state
            self.model = DistilBERTClassifier(self.model_name)
            self.model.load_state_dict(model_data['model_state_dict'])
            self.model.to(self.device)
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")
    
    def get_attention_weights(self, url: str) -> Dict:
        """Get attention weights for a single URL (for interpretability)."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting attention weights")
        
        self.model.eval()
        
        with torch.no_grad():
            # Tokenize URL
            encoding = self.tokenizer(
                url,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            # Get attention weights
            outputs = self.model.bert(input_ids=input_ids, attention_mask=attention_mask)
            attention_weights = outputs.attentions[-1]  # Last layer attention
            
            # Convert to numpy
            attention_weights = attention_weights.cpu().numpy()[0]  # Remove batch dimension
            
            # Get tokens
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
            
            return {
                'url': url,
                'tokens': tokens,
                'attention_weights': attention_weights.tolist()
            }
