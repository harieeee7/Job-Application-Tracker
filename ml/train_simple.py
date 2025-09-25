"""
Simple ML training script for email classification
Uses a basic approach that can be extended to BERT later
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle
import json
import os
from pathlib import Path

def create_simple_model():
    """Train a simple TF-IDF + Logistic Regression model for email classification"""
    
    print("🚀 Starting simple ML training...")
    
    # Load training data
    data_file = "sample_training_data.csv"
    if not os.path.exists(data_file):
        print(f"❌ Error: {data_file} not found!")
        return
    
    print("📊 Loading training data...")
    df = pd.read_csv(data_file)
    print(f"Loaded {len(df)} training examples")
    print(f"Classes: {df['label'].unique()}")
    
    # Prepare features and labels
    X = df['email_text'].values
    y = df['label'].values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print("🔤 Creating TF-IDF features...")
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        lowercase=True
    )
    
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print("🤖 Training classifier...")
    # Train classifier
    classifier = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight='balanced'
    )
    
    classifier.fit(X_train_tfidf, y_train)
    
    # Evaluate
    print("📈 Evaluating model...")
    y_pred = classifier.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                              target_names=label_encoder.classes_))
    
    # Save model
    model_dir = Path("../inference/model")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    print("💾 Saving model...")
    
    # Save components
    with open(model_dir / "vectorizer.pkl", 'wb') as f:
        pickle.dump(vectorizer, f)
    
    with open(model_dir / "classifier.pkl", 'wb') as f:
        pickle.dump(classifier, f)
    
    with open(model_dir / "label_encoder.pkl", 'wb') as f:
        pickle.dump(label_encoder, f)
    
    # Save metadata
    metadata = {
        "model_type": "tfidf_logistic_regression",
        "accuracy": float(accuracy),
        "classes": label_encoder.classes_.tolist(),
        "n_features": X_train_tfidf.shape[1],
        "n_samples": len(X_train)
    }
    
    with open(model_dir / "model_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Model saved to {model_dir}")
    print(f"   - Accuracy: {accuracy:.3f}")
    print(f"   - Classes: {len(label_encoder.classes_)}")
    print(f"   - Features: {X_train_tfidf.shape[1]}")
    
    return True

if __name__ == "__main__":
    create_simple_model()