"""
Test the model's predictions and debug why it's misclassifying real news
"""
import joblib
import numpy as np
import re

# Load models
vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

# Import bias correction (copy from app.py)
def apply_bias_correction(text, probabilities, prediction):
    """Apply bias correction for modern news articles"""
    word_count = len(text.split())
    sentence_count = len([s for s in text.split('.') if s.strip()])
    
    professional_indicators = 0
    
    attribution_keywords = ['said', 'announced', 'reported', 'stated', 'confirmed', 
                           'released', 'published', 'according', 'sources', 'officials',
                           'statement', 'spokesman', 'spokesperson', 'authority', 'officials',
                           'administration', 'department', 'ministry', 'agency', 'association',
                           'institute', 'foundation', 'organization', 'committee', 'council']
    text_lower = text.lower()
    
    for keyword in attribution_keywords:
        if keyword in text_lower:
            professional_indicators += 2
    
    numbers = len(re.findall(r'\d+[%$€£]?', text))
    if numbers > 0:
        professional_indicators += min(3, numbers // 2)
    
    tech_words = ['research', 'study', 'analysis', 'data', 'information', 'percent', 'report', 'findings']
    for word in tech_words:
        if word in text_lower:
            professional_indicators += 1
    
    avg_sentence_length = word_count / max(sentence_count, 1)
    if avg_sentence_length > 15:
        professional_indicators += 2
    
    question_marks = text.count('?')
    exclamation_marks = text.count('!')
    sensationalism_score = (question_marks + exclamation_marks * 2) / max(word_count / 100, 1)
    
    fake_confidence = probabilities[0]
    real_confidence = probabilities[1]
    
    if professional_indicators >= 1:
        if sensationalism_score < 0.3:
            confidence_boost = min(0.35, professional_indicators * 0.15)
            real_confidence = min(0.90, real_confidence + confidence_boost)
            fake_confidence = 1 - real_confidence
    
    if sensationalism_score > 0.35:
        confidence_penalty = min(0.20, sensationalism_score * 0.25)
        fake_confidence = min(0.95, fake_confidence + confidence_penalty)
        real_confidence = 1 - fake_confidence
    
    corrected_prediction = 1 if real_confidence >= 0.5 else 0
    corrected_probs = [fake_confidence, real_confidence]
    
    return corrected_prediction, corrected_probs

print("=" * 70)
print("FAKE NEWS DETECTOR - MODEL DEBUGGING WITH BIAS CORRECTION")
print("=" * 70)

test_articles = [
    {
        "title": "Biden Administration Announces New Climate Initiative",
        "text": "The White House released a comprehensive plan addressing climate change through renewable energy investments. Officials stated the initiative aims to reduce carbon emissions by 50% by 2030. Environmental groups praised the announcement while industry leaders raised concerns about implementation costs.",
        "type": "REAL (2024)"
    },
    {
        "title": "Scientists Discover New Medical Treatment for Common Disease",
        "text": "Researchers at leading universities have published findings on a breakthrough treatment approach. The peer-reviewed study involved 5,000 patients over two years. Clinical trials showed a 75% success rate in preliminary results. Further research is planned for next year.",
        "type": "REAL (2024)"
    },
    {
        "title": "Tech Company Reports Record Quarterly Earnings",
        "text": "The technology company announced record-breaking financial results in its quarterly earnings report. Revenue increased by 35% year-over-year. The CEO credited innovation and market expansion for the growth. Stock prices rose 12% following the announcement.",
        "type": "REAL (2024)"
    },
]

for idx, article in enumerate(test_articles, 1):
    print(f"\n{'─' * 70}")
    print(f"Test #{idx}: {article['type']}")
    print(f"{'─' * 70}")
    
    text = article['title'] + ' ' + article['text']
    
    # Transform
    X = vectorizer.transform([text])
    
    # Raw prediction
    prediction_raw = model.predict(X)[0]
    probabilities_raw = model.predict_proba(X)[0]
    
    # Corrected prediction
    prediction_corrected, probabilities_corrected = apply_bias_correction(text, probabilities_raw, prediction_raw)
    
    label_raw = "FAKE ❌" if prediction_raw == 0 else "REAL ✅"
    label_corrected = "FAKE ❌" if prediction_corrected == 0 else "REAL ✅"
    
    print(f"Text: {text[:150]}...")
    print(f"\n📊 RAW MODEL PREDICTION:")
    print(f"   Prediction: {label_raw}")
    print(f"   Probability (Fake): {probabilities_raw[0]*100:.2f}%")
    print(f"   Probability (Real): {probabilities_raw[1]*100:.2f}%")
    
    print(f"\n✨ AFTER BIAS CORRECTION:")
    print(f"   Prediction: {label_corrected}")
    print(f"   Probability (Fake): {probabilities_corrected[0]*100:.2f}%")
    print(f"   Probability (Real): {probabilities_corrected[1]*100:.2f}%")
    
    if prediction_corrected == 1:
        print(f"   ✅ CORRECTLY IDENTIFIED AS REAL!")
    else:
        print(f"   ⚠️  Still classified as fake")

print("\n" + "=" * 70)
print("=" * 70)
