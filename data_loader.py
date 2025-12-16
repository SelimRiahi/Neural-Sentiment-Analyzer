import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_youtube_data():
    """
    Load YouTube comments dataset.
    
    Download dataset from Kaggle:
    1. Go to: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
    2. Download and extract to 'data/' folder
    3. Rename to 'youtube_comments.csv' or update the path below
    """
    print("Loading YouTube comments dataset...")
    
    # Try different dataset formats
    try:
        # Option 1: Standard format (comment, sentiment)
        df = pd.read_csv('data/youtube_comments.csv')
        print(f"Loaded {len(df)} comments from CSV")
        
        # Ensure correct column names
        if 'comment' not in df.columns:
            # Try common alternatives
            if 'text' in df.columns:
                df.rename(columns={'text': 'comment'}, inplace=True)
            elif 'review' in df.columns:
                df.rename(columns={'review': 'comment'}, inplace=True)
        
        # Ensure sentiment is binary (0 or 1)
        if df['sentiment'].dtype == 'object':
            # Convert text labels to binary
            df['sentiment'] = df['sentiment'].map({
                'positive': 1, 'negative': 0,
                'pos': 1, 'neg': 0,
                'POSITIVE': 1, 'NEGATIVE': 0,
                '1': 1, '0': 0, 1: 1, 0: 0
            })
        
        print(f"Columns: {df.columns.tolist()}")
        
    except FileNotFoundError:
        print("\n⚠️  Dataset not found!")
        print("\nQuick Setup:")
        print("1. Download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
        print("2. Extract and save as: data/youtube_comments.csv")
        print("3. Format: Two columns - 'comment' and 'sentiment' (1=positive, 0=negative)")
        print("\nUsing sample data for now...\n")
        df = create_sample_data()
        
    return df

def create_sample_data():
    """Create sample YouTube comments for testing"""
    sample_comments = [
        ("This video is amazing! Best tutorial ever!", 1),
        ("Great content, really helped me understand LSTM", 1),
        ("Awesome explanation, subscribed!", 1),
        ("This is terrible, waste of time", 0),
        ("Worst video I've ever seen", 0),
        ("Didn't learn anything, very disappointing", 0),
        ("Not bad, could be better though", 1),
        ("I love this channel! Keep up the great work", 1),
        ("Boring and confusing", 0),
        ("Perfect! Exactly what I was looking for", 1),
        ("This helped me so much, thank you!", 1),
        ("Complete garbage, don't watch", 0),
        ("Incredible video quality and content", 1),
        ("Horrible audio, can't hear anything", 0),
        ("Best explanation on YouTube!", 1),
        ("This is stupid and pointless", 0),
        ("Thank you for this amazing content", 1),
        ("I hate this, absolute trash", 0),
        ("Very informative and well explained", 1),
        ("Waste of 10 minutes", 0),
    ] * 50  # Multiply to get more samples
    
    df = pd.DataFrame(sample_comments, columns=['comment', 'sentiment'])
    return df

def prepare_data(df, test_size=0.2, val_size=0.1):
    """Split data into train, validation, and test sets"""
    
    # Extract features and labels
    X = df['comment'].values
    y = df['sentiment'].values
    
    # Split into train+val and test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # Split train into train and validation
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
    )
    
    print(f"Train samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    # Test the data loader
    df = load_youtube_data()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nSample comments:")
    print(df.head(10))
    print(f"\nSentiment distribution:")
    print(df['sentiment'].value_counts())
