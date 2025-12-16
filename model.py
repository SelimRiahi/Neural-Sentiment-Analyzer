import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam

def create_lstm_model(vocab_size, embedding_dim=128, lstm_units=64, max_len=100):
    """
    Create LSTM model for sentiment analysis
    
    Args:
        vocab_size: Size of vocabulary
        embedding_dim: Dimension of word embeddings
        lstm_units: Number of LSTM units
        max_len: Maximum sequence length
    
    Returns:
        Compiled Keras model
    """
    model = Sequential([
        # Embedding layer - converts word indices to dense vectors
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            name='embedding'
        ),
        
        # LSTM layer - processes sequences
        LSTM(lstm_units, return_sequences=False, name='lstm'),
        
        # Dropout for regularization
        Dropout(0.5, name='dropout'),
        
        # Output layer - binary classification (positive/negative)
        Dense(1, activation='sigmoid', name='output')
    ])
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_bidirectional_lstm_model(vocab_size, embedding_dim=128, lstm_units=64, max_len=100):
    """
    Create Bidirectional LSTM model for better performance
    Processes sequences in both forward and backward directions
    """
    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            name='embedding'
        ),
        
        # Bidirectional LSTM - reads text forward and backward
        Bidirectional(LSTM(lstm_units, return_sequences=False), name='bi_lstm'),
        
        Dropout(0.5, name='dropout'),
        
        Dense(1, activation='sigmoid', name='output')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def create_stacked_lstm_model(vocab_size, embedding_dim=128, lstm_units=64, max_len=100):
    """
    Create stacked LSTM model (multiple LSTM layers)
    More powerful but requires more data
    """
    model = Sequential([
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=max_len,
            name='embedding'
        ),
        
        # First LSTM layer - must return sequences for next LSTM
        LSTM(lstm_units, return_sequences=True, name='lstm_1'),
        Dropout(0.3, name='dropout_1'),
        
        # Second LSTM layer
        LSTM(lstm_units // 2, return_sequences=False, name='lstm_2'),
        Dropout(0.3, name='dropout_2'),
        
        Dense(1, activation='sigmoid', name='output')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    # Test model creation
    print("Creating standard LSTM model...")
    model = create_lstm_model(vocab_size=10000, max_len=100)
    model.summary()
    
    print("\n" + "="*50)
    print("\nCreating Bidirectional LSTM model...")
    bi_model = create_bidirectional_lstm_model(vocab_size=10000, max_len=100)
    bi_model.summary()
    
    print("\n" + "="*50)
    print("\nCreating Stacked LSTM model...")
    stacked_model = create_stacked_lstm_model(vocab_size=10000, max_len=100)
    stacked_model.summary()
