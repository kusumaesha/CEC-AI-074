import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# Load the dataset
print("Loading dataset...")
data = pd.read_csv('train.txt', sep=';', names=['text', 'label'], encoding='utf-8')

print(f"Total samples: {len(data)}")
print(f"\nLabel distribution:")
print(data['label'].value_counts())
print("\nSample data:")
print(data.head())

# Split the data
print("\n" + "="*50)
print("Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    data['text'], data['label'], test_size=0.2, random_state=42, stratify=data['label']
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Create and train the model
print("\n" + "="*50)
print("Training Logistic Regression model...")

# Using Logistic Regression
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.8)),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Save the model
print("\n" + "="*50)
print("Saving model...")
with open('emotion_classifier_model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
print("✓ Model saved as 'emotion_classifier_model.pkl'")

# Create confusion matrix visualization
print("\nCreating confusion matrix visualization...")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=pipeline.classes_, 
            yticklabels=pipeline.classes_,
            cbar_kws={'label': 'Count'})
plt.title('Emotion Classification - Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
print("✓ Confusion matrix saved as 'confusion_matrix.png'")

# Test with sample predictions
print("\n" + "="*50)
print("Sample predictions:")
test_samples = [
    "i feel so happy and excited today",
    "i am feeling very sad and depressed",
    "i feel angry about this situation",
    "i love this so much",
    "i am afraid of what will happen",
    "what a surprise this is"
]

for sample in test_samples:
    pred = pipeline.predict([sample])[0]
    # Get probabilities for all classes
    proba = pipeline.predict_proba([sample])[0]
    max_proba = max(proba)
    print(f"\nText: '{sample}'")
    print(f"  Predicted Emotion: {pred} (confidence: {max_proba*100:.1f}%)")

print("\n" + "="*50)
print("✓ Training complete!")
print(f"\nModel Performance Summary:")
print(f"  - Accuracy: {accuracy*100:.2f}%")
print(f"  - Training Samples: {len(X_train)}")
print(f"  - Test Samples: {len(X_test)}")
print(f"  - Emotions Detected: {len(pipeline.classes_)}")
print(f"  - Emotions: {', '.join(pipeline.classes_)}")
print(f"\nFiles created:")
print(f"  1. emotion_classifier_model.pkl - Trained model")
print(f"  2. confusion_matrix.png - Visualization of model performance")
