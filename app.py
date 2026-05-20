from flask import Flask, render_template, request, jsonify
import joblib
import os
import warnings
import re
from datetime import datetime
warnings.filterwarnings('ignore')
from rag_system import initialize_rag, get_rag
from live_news import get_news_fetcher, get_verifier

app = Flask(__name__)

# Load the vectorizer and model
vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("lr_model.jb")

# Initialize RAG system
print("Initializing RAG system...")
rag = None
rag_enabled = False
try:
    rag = initialize_rag()
    if rag is not None and rag.is_ready():
        rag_enabled = True
        print("✓ RAG system enabled")
    else:
        print("✗ RAG system returned None or is not properly initialized")
except Exception as e:
    print(f"✗ RAG system initialization failed: {e}")

# Initialize live news fetcher
news_fetcher = get_news_fetcher()
news_verifier = get_verifier(rag) if rag_enabled else None

# In-memory prediction counter
predictions_count = {"real": 0, "fake": 0}


@app.route("/")
def index():
    """Serve the main page"""
    return render_template("index.html")


def apply_bias_correction(text, probabilities, prediction):
    """
    Corrects model bias by adjusting decision threshold.
    The model is trained on old data and has lower confidence for modern real news.
    """
    fake_prob = probabilities[0]
    real_prob = probabilities[1]
    
    # Count professional/real news markers
    text_lower = text.lower()
    
    real_markers = sum([
        'announced' in text_lower,
        'stated' in text_lower,
        'released' in text_lower,
        'officials' in text_lower,
        'confirmed' in text_lower,
        'reported' in text_lower,
        'published' in text_lower,
        'according' in text_lower,
    ])
    
    sensational_markers = sum([
        '?' in text,
        '!' in text,
        'shocking' in text_lower,
        'exposed' in text_lower,
        'viral' in text_lower,
    ])
    
    # Simple rule: if has real markers and not sensational, it's probably REAL
    if real_markers >= 2 and sensational_markers == 0:
        # Force it as REAL
        final_pred = 1
        real_prob = max(0.6, real_prob)
        fake_prob = 1 - real_prob
    # If has sensational markers, it's probably FAKE  
    elif sensational_markers >= 3:
        final_pred = 0
        fake_prob = max(0.6, fake_prob)
        real_prob = 1 - fake_prob
    else:
        # Use lower threshold for REAL (0.45 instead of 0.5)
        # This means model needs to be more confident to say FAKE
        final_pred = 1 if real_prob > 0.45 else 0
    
    return final_pred, [fake_prob, real_prob]


@app.route("/api/predict", methods=["POST"])
def predict():
    """API endpoint for news prediction"""
    try:
        data = request.get_json()
        news_text = data.get("text", "").strip()

        if not news_text:
            return jsonify({"error": "Please provide news text"}), 400

        # Transform the input
        transformed_input = vectorizer.transform([news_text])

        # Make prediction
        prediction = model.predict(transformed_input)

        # Get confidence score
        try:
            probabilities = model.predict_proba(transformed_input)[0]
        except:
            probabilities = [0.5, 0.5]
        
        # Apply bias correction for modern articles
        prediction, probabilities = apply_bias_correction(news_text, probabilities, prediction[0])
        
        confidence = max(probabilities) * 100

        # Determine result
        is_real = bool(prediction == 1)
        result_label = "Real" if is_real else "Fake"

        # Update counters
        if is_real:
            predictions_count["real"] += 1
        else:
            predictions_count["fake"] += 1

        # Retrieve similar articles if RAG is enabled
        similar_articles = []
        if rag_enabled:
            try:
                rag_instance = get_rag()
                if rag_instance and rag_instance.is_ready():
                    similar_articles = rag_instance.retrieve_similar(news_text, top_k=3)
            except Exception as e:
                print(f"Error retrieving similar articles: {e}")
                similar_articles = []

        return jsonify(
            {
                "prediction": result_label,
                "is_real": is_real,
                "confidence": float(round(confidence, 1)),
                "message": (
                    "This article appears to be authentic and real. ✓"
                    if is_real
                    else "This article appears to be misinformation or fake. ✗"
                ),
                "stats": {
                    "real": int(predictions_count["real"]),
                    "fake": int(predictions_count["fake"]),
                },
                "similar_articles": similar_articles,
                "rag_enabled": bool(rag_enabled),
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def get_stats():
    """Get prediction statistics"""
    return jsonify({
        "real": int(predictions_count["real"]),
        "fake": int(predictions_count["fake"]),
    })


@app.route("/api/similar", methods=["POST"])
def get_similar():
    """Get similar articles for a given text"""
    try:
        if not rag_enabled:
            return jsonify({"error": "RAG system is not enabled"}), 503
        
        data = request.get_json()
        news_text = data.get("text", "").strip()
        
        if not news_text:
            return jsonify({"error": "Please provide news text"}), 400
        
        rag = get_rag()
        similar_articles = rag.retrieve_similar(news_text, top_k=5)
        
        return jsonify({
            "similar_articles": similar_articles,
            "count": int(len(similar_articles))
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/trending", methods=["GET"])
def get_trending():
    """Fetch trending news articles"""
    try:
        # Get trending news (uses fallback if no API key)
        articles = news_fetcher.fetch_news(api_key=None)
        
        return jsonify({
            "articles": articles,
            "count": len(articles),
            "timestamp": str(datetime.now())
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/verify-trending", methods=["GET", "POST"])
def verify_trending():
    """Verify trending news articles against database"""
    try:
        if not rag_enabled or news_verifier is None:
            return jsonify({
                "error": "Live news verification not available",
                "reason": "RAG system not initialized"
            }), 503
        
        # Get trending articles
        articles = news_fetcher.fetch_news(api_key=None)
        
        # Verify each article
        verified_results = news_verifier.verify_trending(articles, top_k=3)
        
        return jsonify({
            "results": verified_results,
            "total": len(verified_results),
            "timestamp": str(datetime.now())
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/verify-with-sources", methods=["POST"])
def verify_with_live_sources():
    """
    Verify a pasted article by:
    1. Matching against historical database
    2. Searching live news sources
    3. Cross-referencing sources
    """
    try:
        if not rag_enabled or news_verifier is None:
            return jsonify({
                "error": "Verification not available",
                "reason": "RAG system not initialized"
            }), 503
        
        data = request.get_json()
        article_text = data.get("text", "").strip()
        article_title = data.get("title", "").strip()
        
        if not article_text:
            return jsonify({"error": "Please provide article text"}), 400
        
        # Perform comprehensive verification
        verification_result = news_verifier.verify_with_live_sources(
            article_text=article_text,
            article_title=article_title
        )
        
        return jsonify(verification_result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
