# Emotion Classification Model - Training Report

## Dataset Summary
- **Total Samples**: 16,000 text samples
- **Emotions Classified**: 6 classes
  - Joy: 5,362 (33.5%)
  - Sadness: 4,666 (29.2%)
  - Anger: 2,159 (13.5%)
  - Fear: 1,937 (12.1%)
  - Love: 1,304 (8.2%)
  - Surprise: 572 (3.6%)

## Training Configuration
- **Algorithm**: Logistic Regression
- **Feature Extraction**: TF-IDF Vectorizer
  - Max Features: 5,000
  - N-grams: (1, 2) - unigrams and bigrams
  - Min Document Frequency: 2
  - Max Document Frequency: 0.8
- **Training/Test Split**: 80/20 (12,800 training, 3,200 test)

## Model Performance

### Overall Metrics
- **Accuracy**: 83.16%
- **Macro Average F1-Score**: 0.76
- **Weighted Average F1-Score**: 0.82

### Per-Emotion Performance
| Emotion  | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Anger    | 0.92      | 0.72   | 0.81     | 432     |
| Fear     | 0.85      | 0.73   | 0.79     | 387     |
| Joy      | 0.78      | 0.95   | 0.85     | 1,072   |
| Love     | 0.84      | 0.56   | 0.67     | 261     |
| Sadness  | 0.86      | 0.92   | 0.89     | 933     |
| Surprise | 0.94      | 0.41   | 0.57     | 115     |

## Model Insights
- **Best Performing**: Sadness (F1: 0.89) - High precision and recall
- **Good Performance**: Anger (F1: 0.81) and Fear (F1: 0.79)
- **Challenging**: Surprise (F1: 0.57) - Limited samples in dataset
- **Note**: The model shows excellent precision for Anger and Surprise, but lower recall for Surprise due to class imbalance

## Generated Files

### 1. `emotion_classifier_model.pkl` (430 KB)
   - Trained Logistic Regression model
   - Includes TF-IDF vectorizer
   - Ready for production predictions

### 2. `confusion_matrix.png`
   - Visual representation of model predictions vs. actual labels
   - Shows where the model is making errors
   - Useful for understanding model behavior

### 3. `train_emotion_classifier.py`
   - Complete training script
   - Can be re-run to retrain the model
   - Includes data loading, preprocessing, training, and evaluation

### 4. `predict_emotion.py`
   - Interactive prediction script
   - Load and use the trained model for new predictions
   - Shows confidence scores for all emotions

## How to Use

### For Predictions (Interactive Mode)
```bash
python predict_emotion.py
```
Then enter any text to classify its emotion.

### For Batch Predictions
```python
import pickle

# Load model
with open('emotion_classifier_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Predict
text = "i feel so happy and excited"
emotion = model.predict([text])[0]
confidence = model.predict_proba([text])[0]

print(f"Emotion: {emotion}")
print(f"Confidence: {max(confidence)*100:.2f}%")
```

## Recommendations

1. **Data Imbalance**: Consider data augmentation for minority classes (Surprise)
2. **Model Improvement**: Experiment with:
   - Different vectorizers (Word2Vec, GloVe)
   - Ensemble methods
   - Neural networks (LSTM, BERT)
3. **Preprocessing**: Consider:
   - Lemmatization/Stemming
   - Removing stopwords
   - Handling negations
4. **Threshold Tuning**: Adjust prediction confidence thresholds based on use case

## Requirements
- pandas
- scikit-learn
- matplotlib
- seaborn
- pickle (built-in)

Install with:
```bash
pip install pandas scikit-learn matplotlib seaborn
```

---
**Training Date**: April 15, 2026
**Model Version**: 1.0
