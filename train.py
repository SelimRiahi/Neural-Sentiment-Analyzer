import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from data_loader import load_youtube_data, prepare_data
from preprocessor import TextPreprocessor
from model import create_lstm_model, create_bidirectional_lstm_model, create_stacked_lstm_model

def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation accuracy/loss"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"\nTraining history plot saved to {save_path}")
    plt.close()

def train_model(model_type='lstm', epochs=50, batch_size=32):
    """
    Train sentiment analysis model
    
    Args:
        model_type: Type of model - 'lstm', 'bidirectional', or 'stacked'
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    print("="*60)
    print(f"Training {model_type.upper()} Model for YouTube Sentiment Analysis")
    print("="*60)
    
    # Load data
    print("\n[1/6] Loading data...")
    df = load_youtube_data()
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_data(df)
    
    # Preprocess text
    print("\n[2/6] Preprocessing text...")
    preprocessor = TextPreprocessor(max_words=10000, max_len=100)
    X_train_seq = preprocessor.fit_transform(X_train)
    X_val_seq = preprocessor.transform(X_val)
    X_test_seq = preprocessor.transform(X_test)
    
    # Save preprocessor
    preprocessor.save('models/preprocessor.pkl')
    
    # Create model
    print(f"\n[3/6] Creating {model_type} model...")
    vocab_size = min(10000, len(preprocessor.tokenizer.word_index) + 1)
    
    if model_type == 'lstm':
        model = create_lstm_model(vocab_size=vocab_size, max_len=100)
    elif model_type == 'bidirectional':
        model = create_bidirectional_lstm_model(vocab_size=vocab_size, max_len=100)
    elif model_type == 'stacked':
        model = create_stacked_lstm_model(vocab_size=vocab_size, max_len=100)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model.summary()
    
    # Setup callbacks
    callbacks = [
        # Save best model
        ModelCheckpoint(
            'models/best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        # Stop training if no improvement
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce learning rate if plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1
        )
    ]
    
    # Train model
    print(f"\n[4/6] Training model for {epochs} epochs...")
    history = model.fit(
        X_train_seq, y_train,
        validation_data=(X_val_seq, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print("\n[5/6] Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(X_test_seq, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    
    # Plot training history
    print("\n[6/6] Generating plots...")
    plot_training_history(history, save_path='models/training_history.png')
    
    # Save final model
    model.save('models/final_model.h5')
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best model saved to: models/best_model.h5")
    print(f"Final model saved to: models/final_model.h5")
    print(f"Preprocessor saved to: models/preprocessor.pkl")
    print("="*60)
    
    return model, history, test_accuracy

if __name__ == "__main__":
    import os
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Train model - try different types!
    # Options: 'lstm', 'bidirectional', 'stacked'
    model, history, accuracy = train_model(
        model_type='bidirectional',  # Change this to try different models
        epochs=50,
        batch_size=32
    )
    
    print(f"\n✓ Final Test Accuracy: {accuracy:.2%}")
