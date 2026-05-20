# 📰 Fake News Detection Web App

A simple yet effective **Fake News Detection** system built using **Machine Learning** and **Flask**. This application predicts whether a given news article is **Real** or **Fake** based on its content.

---

## 📌 Problem Statement

In today’s digital world, the spread of **fake news** has become a serious concern. Misinformation can influence public opinion, manipulate behavior, and cause real-world consequences. To tackle this, we need a system that can intelligently classify news articles as either genuine or fabricated using machine learning.

---

## 📖 Project Description

This project focuses on building a machine learning model that learns the writing patterns of both real and fake news articles and uses that learning to detect whether a new article is legitimate or not. The model is integrated into a **Flask web application** with both a modern HTML/CSS/JavaScript frontend and a REST API to provide predictions.

Users simply paste any news article into the input box, and the app will classify it as either **"Real"** or **"Fake"** based on the model's output.

---
## 🎬 Demo Video

[![Demo Video Thumbnail](https://raw.githubusercontent.com/Chandrashekar0123/Fake-news-detection/main/assets/thumbnail.png)](https://raw.githubusercontent.com/Chandrashekar0123/Fake-news-detection/main/Fake%20-News-Detection.mp4)

Click the image above to watch the demo video.

✅ The video walkthrough includes:
- GUI interface overview
- Model input and output demonstration
- Real-time fake news detection

---

## 🧠 Theory (How it Works)

1. **Text Preprocessing**: The text is cleaned to remove noise like punctuation, numbers, and stop words.
2. **Feature Extraction**: A vectorizer converts text into numerical format the machine can understand.
3. **Classification**: A pre-trained **Random Forest Classifier** processes the vector and makes a prediction.
4. **Prediction Output**: The result is displayed on the web interface.

---

## 💻 How to Run the App

```bash
# Clone the repository
git clone https://github.com/Chandrashekar0123/Fake-news-detection.git
cd Fake-news-detection

# Create and activate virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the Flask web app
python app.py
```

The application will start on **http://127.0.0.1:5000** in development mode.

### API Endpoints

- `GET /` - Serves the web interface
- `POST /api/predict` - Predicts whether a news article is real or fake
  - Request body: `{"text": "your news article text here"}`
  - Response: `{"prediction": "Real/Fake", "is_real": true/false, "confidence": 85.5, "message": "..."}`
- `GET /api/stats` - Returns prediction statistics

---

## 🛠️ Tech Stack

- **Python** 3.9+
- **Flask** - Web framework
- **Scikit-learn** - Machine learning library
- **Joblib** - Model serialization
- **HTML/CSS/JavaScript** - Frontend
- **REST API** - Backend communication

---

## 📁 Project Structure

```
Fake-news-detection/
├── app.py                    # Main Flask application
├── fake_news_detection.py    # Model training script
├── requirements.txt          # Python dependencies
├── templates/
│   └── index.html           # HTML frontend
├── static/
│   ├── style.css            # CSS styling
│   └── script.js            # JavaScript functionality
├── lr_model.jb              # Trained Logistic Regression model
├── vectorizer.jb            # TF-IDF vectorizer
├── Dataset/
│   ├── Fake.csv             # Fake news dataset
│   └── True.csv             # True news dataset
└── README.md                # This file
```

---

## ✨ Features

- 📰 Paste any news article to get a prediction
- 🧠 Machine Learning-powered analysis using Logistic Regression
- ⚡ Fast and responsive modern web interface
- 🎯 High accuracy text classification
- 📊 Real-time prediction statistics
- 🔌 RESTful API for programmatic access
- 📱 Fully responsive design (works on mobile and desktop)
- 🚀 Flask-based production-ready backend

---


## 🙌 Credits

Developed with ❤️ by **Chandrashekar**  
🔗 GitHub: [Chandrashekar0123](https://github.com/Chandrashekar0123)

---

## ⭐ Show Some Love

If you found this project useful, give it a ⭐ and share it with others!
