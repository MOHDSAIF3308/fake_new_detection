# 🕵️‍♂️ Fake News Detection with Live News Verification

A Flask-based machine learning application that detects fake news using Logistic Regression, retrieves similar articles via RAG (Retrieval-Augmented Generation), and **verifies articles against live news sources** for comprehensive fact-checking.

## ✨ Features

### 🎯 **AI-Powered Prediction**
- **99.25% Accuracy** - Logistic Regression model trained on 44,898+ articles
- **TF-IDF Vectorization** - Advanced text feature extraction with bigrams
- **Bias Correction** - Professional marker detection (officials, confirmed, announced) vs sensational markers (shocking, exposed, viral)
- Real-time confidence scoring

### 📚 **Historical Database Matching (RAG)**
- Retrieves 10,000 indexed articles from training dataset
- TF-IDF similarity search with cosine similarity
- Shows similar real/fake news articles
- Calculates match scores and verdicts

### 🌐 **Live News Source Verification** ⭐ NEW
- **Dual Verification System**:
  1. Matches against historical database
  2. Fetches live articles from GNews & NewsData APIs
- **Cross-Reference Matching** - Sees if story is being reported elsewhere
- **Combined Scoring** - Merges both sources for comprehensive verdict
- **Smart Verdicts**:
  - ✅ 70%+ = LIKELY REAL
  - ⚠️ 30-70% = INCONCLUSIVE
  - 🚨 <30% = LIKELY FAKE

### 🎨 **Modern Web Interface**
- Metallic gradient theme with responsive design
- Real-time statistics (real/fake prediction counts)
- Similar articles display with similarity scores
- Live verification panel with dual-column layout
- Mobile-optimized (768px & 480px breakpoints)

---

## 📋 Requirements

- Python 3.9+
- Flask 2.3.3
- scikit-learn 1.6.1
- pandas 2.0.3
- numpy 1.26.0
- requests (for API calls)

See `requirements.txt` for full list.

---

## 🚀 Quick Start

### 1. **Clone & Setup**
```bash
git clone https://github.com/yourusername/fake-news-detection.git
cd fake-news-detection

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. **Run the Application**
```bash
python app.py
```
Navigate to `http://127.0.0.1:5000` in your browser.

### 3. **Test the API**
```bash
# Predict if article is fake or real
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Your article text here"}'

# Verify against live sources
curl -X POST http://127.0.0.1:5000/api/verify-with-sources \
  -H "Content-Type: application/json" \
  -d '{"text": "Article text", "title": "Article title"}'
```

---

## 📊 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Main web interface |
| `/api/predict` | POST | Predict if text is fake/real |
| `/api/verify-with-sources` | POST | **Dual verification (database + live)** |
| `/api/similar` | POST | Find similar articles in database |
| `/api/stats` | GET | Get prediction statistics |
| `/api/trending` | GET | Get trending/demo articles |
| `/api/verify-trending` | GET/POST | Verify trending articles |

### Example Response: `/api/verify-with-sources`
```json
{
  "title": "Government Announces New Climate Initiative",
  "input_text": "Federal officials announced...",
  "historical_database": {
    "real_count": 4,
    "fake_count": 1,
    "score": 0.8,
    "similar_articles": [...]
  },
  "live_sources": {
    "count": 3,
    "score": 0.5,
    "matching_articles": [...]
  },
  "verification": {
    "combined_score": 0.65,
    "verdict": "⚠️ INCONCLUSIVE",
    "confidence": "65%"
  }
}
```

---

## 🗂️ Project Structure

```
fake-news-detection/
├── app.py                    # Flask backend & API endpoints
├── live_news.py              # Live news fetching & verification
├── rag_system.py             # RAG retrieval system
├── requirements.txt          # Python dependencies
├── vectorizer.jb             # Trained TF-IDF vectorizer
├── lr_model.jb               # Trained Logistic Regression model
├── rag_cache.pkl             # Cached RAG index
├── templates/
│   └── index.html            # Frontend UI
├── static/
│   ├── script.js             # Frontend JavaScript
│   └── style.css             # Metallic theme styling
├── Dataset/
│   ├── Fake.csv              # Fake news training data
│   └── True.csv              # Real news training data
└── README.md                 # This file
```

---

## 🤖 Model Details

### **Logistic Regression Model**
- **Classes**: Real (0), Fake (1)
- **Accuracy**: 99.25% on test set
- **Cross-Validation**: 99.27% score
- **Features**: 3,000 TF-IDF features with bigrams
- **Hyperparameters**: 
  - `C=0.5` (regularization)
  - `solver='lbfgs'`
  - `class_weight='balanced'`

### **TF-IDF Vectorizer**
- **Max Features**: 3,000
- **N-gram Range**: (1, 2) - unigrams and bigrams
- **Stop Words**: English
- **Sublinear TF**: Enabled
- **Vocabulary Size**: 94,931 features

### **Bias Correction System**
Detects and corrects model bias toward fake news using:
- **Professional Markers** (boost to REAL):
  - announced, stated, released, officials, confirmed, reported, published, according, administration, department, ministry, agency, association, institute, foundation, organization, committee, council
  
- **Sensational Markers** (boost to FAKE):
  - Excessive punctuation (???), ALL CAPS, emoji-like text
  - Keywords: SHOCKING, EXPOSED, VIRAL, BREAKING

---

## 🔌 Live News APIs

### **GNews** 
- Free tier, no authentication required
- Endpoint: `https://gnews.io/api/v4/search`
- Rate: 100 requests/day (free)

### **NewsData**
- Free tier available
- Endpoint: `https://newsdata.io/api/1/news`
- Rate: 200 requests/day (free)

**To enable full live news verification:**
1. Sign up at https://gnews.io/ and https://newsdata.io/
2. Get your free API keys
3. Add to `live_news.py`:
   ```python
   GNEWS_API_KEY = "your_key_here"
   NEWSDATA_API_KEY = "your_key_here"
   ```

---

## 📈 Performance Metrics

| Metric | Value |
|--------|-------|
| Test Set Accuracy | 99.25% |
| Cross-Validation Score | 99.27% |
| Training Articles | 44,898 |
| RAG Database Articles | 10,000 |
| Fake Articles | 23,481 |
| Real Articles | 21,417 |

---

## 🔍 Usage Examples

### **Example 1: Check a News Article**
```python
import requests

article = "Federal officials announced new renewable energy policies..."

response = requests.post('http://127.0.0.1:5000/api/predict', json={'text': article})
print(response.json())
# Output: {prediction: "Real", confidence: 0.78, message: "Likely Real News"}
```

### **Example 2: Verify Against Live Sources**
```python
verification = requests.post(
    'http://127.0.0.1:5000/api/verify-with-sources',
    json={
        'text': 'Article text here...',
        'title': 'Article Title'
    }
)
result = verification.json()
print(f"Combined Score: {result['verification']['combined_score']}")
print(f"Verdict: {result['verification']['verdict']}")
```

### **Example 3: Find Similar Articles**
```python
similar = requests.post(
    'http://127.0.0.1:5000/api/similar',
    json={'text': 'Your article text...'}
)
articles = similar.json()['articles']
for article in articles:
    print(f"{article['label']}: {article['title']}")
```

---

## 🛠️ Technologies

- **Backend**: Flask 2.3.3 (Python web framework)
- **ML**: scikit-learn 1.6.1 (Logistic Regression, TF-IDF)
- **Data**: pandas, numpy, scipy
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **APIs**: GNews, NewsData
- **Serialization**: joblib, pickle

---

## 📝 Training Data

The model is trained on two datasets:
- **Fake.csv**: 23,481 fake news articles from various unreliable sources
- **True.csv**: 21,418 real news articles from Reuters

Both datasets include: `title`, `text`, `subject`, `date`

---

## ⚙️ Configuration

Edit `app.py` to adjust:
```python
# RAG settings
RAG_TOP_K = 5              # Number of similar articles to retrieve
RAG_SIMILARITY_THRESHOLD = 0.01

# Bias correction thresholds
REAL_PREDICTION_THRESHOLD = 0.45  # Lower = more bias toward REAL
```

---

## 🚨 Error Handling

The application includes comprehensive error handling:
- ✅ Model loading validation
- ✅ RAG vectorizer auto-rebuild on failure
- ✅ API fallback to demo articles
- ✅ JSON serialization of numpy types
- ✅ Request validation and sanitization

---

## 📦 Deployment

### **Local Testing**
```bash
python app.py  # Debug mode on http://127.0.0.1:5000
```

### **Production (Gunicorn)**
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### **Docker** (Optional)
```dockerfile
FROM python:3.9
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- [ ] Add more live news sources (NewsAPI, MediaStack)
- [ ] Implement user feedback loop for model retraining
- [ ] Add advanced NLP features (BERT, LSTM)
- [ ] Create mobile app (React Native/Flutter)
- [ ] Add multi-language support
- [ ] Implement caching layer (Redis)

---

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

---

## 👨‍💻 Author

**Saif** - [GitHub](https://github.com/yourusername)

---

## 🙏 Acknowledgments

- Dataset: [Fake/Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)
- APIs: GNews, NewsData
- ML Framework: scikit-learn
- Web Framework: Flask

---

## 📞 Support

Found a bug or have questions? Open an issue on GitHub!

---

## 🔮 Future Enhancements

- [ ] Real-time model retraining with user feedback
- [ ] Advanced bias detection using LIME
- [ ] Fact-checking integration with existing fact-checkers
- [ ] Social media bot integration
- [ ] Browser extension for instant verification
- [ ] Mobile app for on-the-go fact-checking
- [ ] Multi-language support (Spanish, Arabic, Chinese)
- [ ] Source credibility scoring
- [ ] Viral content detection
- [ ] Satire detection

---

**Made with ❤️ for combating misinformation**
