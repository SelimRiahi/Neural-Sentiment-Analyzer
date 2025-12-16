# YouTube Comment Sentiment Analysis with LSTM

A deep learning project that classifies YouTube comments as positive or negative using LSTM neural networks.

## 🎯 Project Overview

This project uses Long Short-Term Memory (LSTM) networks to analyze the sentiment of YouTube comments. The model learns to distinguish between positive and negative comments, handling challenges like slang, emojis, and informal language.

## 🏗️ Architecture

- **Embedding Layer**: Converts words to dense vector representations
- **LSTM Layer**: Processes sequences and captures context
- **Dropout Layer**: Prevents overfitting
- **Dense Output**: Binary classification (positive/negative)

### Model Variants Available:

1. **Standard LSTM** - Simple and effective
2. **Bidirectional LSTM** - Reads text forward and backward (recommended)
3. **Stacked LSTM** - Multiple LSTM layers for complex patterns

## 📁 Project Structure

```
.
├── data_loader.py       # Load and prepare datasets
├── preprocessor.py      # Text cleaning and tokenization
├── model.py            # LSTM model architectures
├── train.py            # Training script
├── predict.py          # Inference and testing
├── requirements.txt    # Python dependencies
├── data/              # Dataset folder (add your data here)
└── models/            # Saved models and preprocessor
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data

**Option A: Use Sample Data (for testing)**
The project includes sample data to get started quickly.

**Option B: Use Real YouTube Comments**

- Download a YouTube comments dataset from Kaggle or collect your own
- Place it as `data/youtube_comments.csv` with columns: `comment`, `sentiment`
- Format: sentiment should be 1 (positive) or 0 (negative)

**Option C: Collect Your Own**
You can use the YouTube Data API to collect comments from specific videos.

### 3. Train the Model

```bash
python train.py
```

This will:

- Load and preprocess the data
- Create and train the LSTM model
- Save the best model to `models/best_model.h5`
- Generate training plots

### 4. Test Predictions

```bash
python predict.py
```

This launches an interactive demo where you can:

- See example predictions
- Test your own comments
- Get confidence scores

## 💡 Usage Examples

### Training with Different Models

Edit `train.py` to try different architectures:

```python
# Standard LSTM
model, history, accuracy = train_model(model_type='lstm')

# Bidirectional LSTM (recommended)
model, history, accuracy = train_model(model_type='bidirectional')

# Stacked LSTM (for larger datasets)
model, history, accuracy = train_model(model_type='stacked')
```

### Making Predictions

```python
from predict import SentimentPredictor

predictor = SentimentPredictor()

comment = "This video is amazing!"
sentiment, confidence = predictor.predict(comment)
print(f"{sentiment} ({confidence:.2%})")
# Output: Positive (95.4%)
```

## 📊 Expected Results

With proper training data:

- Training Accuracy: 85-95%
- Validation Accuracy: 80-90%
- Test Accuracy: 80-90%

Note: Sample data will give lower accuracy. Use a real dataset for better results.

## 🎓 Understanding LSTM for Sentiment Analysis

**Why LSTM?**

- Remembers long-term context in sentences
- Handles variable-length comments
- Captures word order and relationships
- Better than simple RNNs at avoiding vanishing gradients

**How It Works:**

1. Text is cleaned and tokenized
2. Words are converted to embeddings (dense vectors)
3. LSTM processes the sequence and learns patterns
4. Output layer predicts positive/negative

## 🔧 Hyperparameters to Tune

In `model.py` and `train.py`:

- `max_words`: Vocabulary size (default: 10000)
- `max_len`: Maximum comment length (default: 100)
- `embedding_dim`: Embedding size (default: 128)
- `lstm_units`: LSTM layer size (default: 64)
- `learning_rate`: Optimizer learning rate (default: 0.001)
- `batch_size`: Training batch size (default: 32)
- `epochs`: Training epochs (default: 50)

## 📈 Improving Performance

1. **Get More Data**: The model improves significantly with more training examples
2. **Try Bidirectional LSTM**: Often performs better than standard LSTM
3. **Adjust Sequence Length**: Longer for detailed comments, shorter for quick feedback
4. **Tune Hyperparameters**: Experiment with embedding size and LSTM units
5. **Add More Layers**: Try the stacked LSTM for complex patterns

## 🌐 Getting Real YouTube Data

### Option 1: Kaggle Datasets

- [YouTube Spam Collection](https://www.kaggle.com/)
- Search for "YouTube comments sentiment"

### Option 2: YouTube API

```python
# You'll need to set up YouTube Data API v3
# Then collect comments from specific videos
```

### Option 3: Manual Collection

- Export comments from popular videos
- Label them as positive (1) or negative (0)
- Save as CSV with columns: comment, sentiment

## 🐛 Troubleshooting

**"Dataset not found" error**

- The project will create sample data automatically
- Add real data to `data/youtube_comments.csv` for better results

**Low accuracy**

- Make sure you have enough training data (at least 1000+ samples)
- Try the bidirectional model
- Increase training epochs

**Model not loading**

- Run `train.py` first to create the model
- Check that files exist in `models/` folder

## 📚 Next Steps

1. Collect a larger, real-world dataset
2. Experiment with different architectures
3. Add multi-class sentiment (positive/neutral/negative)
4. Try attention mechanisms
5. Deploy as a web API or Chrome extension

## 📝 License

Free to use for learning and projects!

---

**Happy coding! 🚀**
