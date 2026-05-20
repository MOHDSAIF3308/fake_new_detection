"""
Train/retrain the fake news detection model with improved hyperparameters
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("FAKE NEWS DETECTION MODEL TRAINING")
print("=" * 60)

# Load datasets
print("\n📂 Loading datasets...")
try:
    fake_df = pd.read_csv("Dataset/Fake.csv")
    true_df = pd.read_csv("Dataset/True.csv")
    print(f"✓ Fake news articles: {len(fake_df)}")
    print(f"✓ Real news articles: {len(true_df)}")
except Exception as e:
    print(f"✗ Error loading datasets: {e}")
    exit(1)

# Prepare data
print("\n🔧 Preparing data...")
fake_df['label'] = 0
true_df['label'] = 1

# Combine datasets
df = pd.concat([fake_df, true_df], ignore_index=True)

# Use title + text for better feature representation
df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
df = df[['content', 'label']].dropna()

print(f"✓ Total samples: {len(df)}")
print(f"✓ Class distribution - Real: {(df['label']==1).sum()}, Fake: {(df['label']==0).sum()}")

# Train-test split (80-20)
print("\n📊 Splitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    df['content'], df['label'], 
    test_size=0.2, 
    random_state=42,
    stratify=df['label']  # Maintain class balance
)
print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Testing samples: {len(X_test)}")

# Vectorization with optimized hyperparameters
print("\n🔤 Building TF-IDF vectorizer...")
vectorizer = TfidfVectorizer(
    max_features=3000,      # Reduced from 5000 to focus on important features
    ngram_range=(1, 2),     # Use both unigrams and bigrams
    min_df=2,               # Ignore very rare words
    max_df=0.8,             # Ignore very common words
    lowercase=True,
    stop_words='english',
    sublinear_tf=True       # Apply sublinear term frequency scaling
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
print(f"✓ Vocabulary size: {len(vectorizer.get_feature_names_out())}")

# Train model with optimized hyperparameters
print("\n🤖 Training Logistic Regression model...")
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver='lbfgs',          # Better for small datasets
    class_weight='balanced'  # Handle class imbalance
)

model.fit(X_train_tfidf, y_train)
print("✓ Model trained successfully")

# Evaluate on test set
print("\n📈 Model Performance (Test Set):")
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f"✓ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Cross-validation
print("\n✓ Cross-validation scores (5-fold):")
cv_scores = cross_val_score(model, X_train_tfidf, y_train, cv=5, scoring='accuracy')
print(f"  Scores: {[f'{s:.4f}' for s in cv_scores]}")
print(f"  Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Detailed metrics
print("\n📊 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

print("\n📋 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"  True Negatives: {cm[0, 0]}")
print(f"  False Positives: {cm[0, 1]}")
print(f"  False Negatives: {cm[1, 0]}")
print(f"  True Positives: {cm[1, 1]}")

# Save models
print("\n💾 Saving models...")
try:
    joblib.dump(vectorizer, 'vectorizer.jb')
    joblib.dump(model, 'lr_model.jb')
    print("✓ Vectorizer saved as 'vectorizer.jb'")
    print("✓ Model saved as 'lr_model.jb'")
except Exception as e:
    print(f"✗ Error saving models: {e}")
    exit(1)

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
print("\nNext steps:")
print("1. Restart Flask app: python app.py")
print("2. Test with real recent news articles")
print("3. If accuracy is still low, consider:")
print("   - Using more training data")
print("   - Adjusting hyperparameters")
print("   - Using ensemble methods (Random Forest, SVM)")
