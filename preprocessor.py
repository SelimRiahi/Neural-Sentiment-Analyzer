import re
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

class TextPreprocessor:
    def __init__(self, max_words=10000, max_len=100):
        """
        Initialize text preprocessor
        
        Args:
            max_words: Maximum number of words to keep in vocabulary
            max_len: Maximum length of sequences (padding/truncating)
        """
        self.max_words = max_words
        self.max_len = max_len
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        
    def clean_text(self, text):
        """Clean and normalize text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Keep letters, numbers, and basic punctuation
        text = re.sub(r'[^a-z0-9\s!?.,]', '', text)
        
        return text
    
    def fit(self, texts):
        """Fit tokenizer on training texts"""
        cleaned_texts = [self.clean_text(text) for text in texts]
        self.tokenizer.fit_on_texts(cleaned_texts)
        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        
    def transform(self, texts):
        """Transform texts to padded sequences"""
        cleaned_texts = [self.clean_text(text) for text in texts]
        sequences = self.tokenizer.texts_to_sequences(cleaned_texts)
        padded = pad_sequences(sequences, maxlen=self.max_len, padding='post', truncating='post')
        return padded
    
    def fit_transform(self, texts):
        """Fit and transform in one step"""
        self.fit(texts)
        return self.transform(texts)
    
    def save(self, filepath='preprocessor.pkl'):
        """Save preprocessor to file"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'max_words': self.max_words,
                'max_len': self.max_len,
                'tokenizer': self.tokenizer
            }, f)
        print(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load(cls, filepath='preprocessor.pkl'):
        """Load preprocessor from file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        preprocessor = cls(max_words=data['max_words'], max_len=data['max_len'])
        preprocessor.tokenizer = data['tokenizer']
        print(f"Preprocessor loaded from {filepath}")
        return preprocessor

if __name__ == "__main__":
    # Test preprocessor
    sample_texts = [
        "This is AMAZING!!! Best video ever 🔥",
        "Check out my channel: http://youtube.com/spam",
        "terrible    video...   waste of time!!!",
        "LOL this is so funny 😂😂😂"
    ]
    
    preprocessor = TextPreprocessor(max_words=1000, max_len=50)
    sequences = preprocessor.fit_transform(sample_texts)
    
    print("\nOriginal texts:")
    for text in sample_texts:
        print(f"  {text}")
    
    print("\nCleaned and tokenized:")
    for i, seq in enumerate(sequences):
        print(f"  {sample_texts[i][:50]}...")
        print(f"  -> {seq[:20]}...")
