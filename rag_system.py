import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

class LightweightRAG:
    """Lightweight RAG system using TF-IDF for retrieving similar news articles"""
    
    def __init__(self):
        """Initialize RAG system"""
        self.vectorizer = None
        self.vectors = None
        self.articles = []
        self.cache_file = "rag_cache.pkl"

    def _is_vectorizer_fitted(self):
        """Check if the TF-IDF vectorizer has been fitted"""
        return self.vectorizer is not None and hasattr(self.vectorizer, "idf_")

    def is_ready(self):
        """Check if RAG has a fitted vectorizer and indexed vectors"""
        return self._is_vectorizer_fitted() and self.vectors is not None and len(self.articles) > 0
        
    def load_or_build_index(self, force_rebuild=False):
        """Load existing index or build new one from datasets"""
        if not force_rebuild and os.path.exists(self.cache_file):
            print("Loading existing RAG index from cache...")
            try:
                self._load_cache()
                print(f"✓ RAG loaded with {len(self.articles)} articles")
                return True
            except Exception as e:
                print(f"Failed to load cache: {e}. Rebuilding...")
                
        print("Building new RAG index from datasets...")
        try:
            self._build_index_from_datasets()
            print(f"✓ RAG built with {len(self.articles)} articles")
            return True
        except Exception as e:
            print(f"Failed to build RAG: {e}")
            return False
            
    def _build_index_from_datasets(self):
        """Build RAG index from Fake.csv and True.csv"""
        articles = []
        
        # Load fake news
        try:
            fake_df = pd.read_csv("Dataset/Fake.csv")
            for idx, row in fake_df.head(5000).iterrows():
                text = str(row.get("text", ""))
                if len(text) > 50:
                    articles.append({
                        "text": text[:1000],
                        "title": str(row.get("title", ""))[:200],
                        "label": "Fake",
                        "subject": str(row.get("subject", ""))
                    })
        except Exception as e:
            print(f"Error loading Fake.csv: {e}")
        
        # Load true news
        try:
            true_df = pd.read_csv("Dataset/True.csv")
            for idx, row in true_df.head(5000).iterrows():
                text = str(row.get("text", ""))
                if len(text) > 50:
                    articles.append({
                        "text": text[:1000],
                        "title": str(row.get("title", ""))[:200],
                        "label": "Real",
                        "subject": str(row.get("subject", ""))
                    })
        except Exception as e:
            print(f"Error loading True.csv: {e}")
        
        if not articles:
            raise ValueError("No articles found in datasets!")
        
        # Create vectorizer and fit on all texts
        texts = [f"{article['title']} {article['text']}" for article in articles]
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.vectors = self.vectorizer.fit_transform(texts)
        self.articles = articles
        
        # Save to cache
        self._save_cache()
        
    def _save_cache(self):
        """Save everything to a single cache file"""
        try:
            cache_data = {
                'vectorizer': self.vectorizer,
                'vectors': self.vectors,
                'articles': self.articles
            }
            with open(self.cache_file, 'wb') as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"✓ Saved RAG cache to {self.cache_file}")
        except Exception as e:
            print(f"Error saving cache: {e}")
        
    def _load_cache(self):
        """Load everything from cache file"""
        with open(self.cache_file, 'rb') as f:
            cache_data = pickle.load(f)
        
        self.vectorizer = cache_data['vectorizer']
        self.vectors = cache_data['vectors']
        self.articles = cache_data['articles']
        
        if not self.is_ready():
            raise ValueError("Cached RAG data is incomplete or vectorizer is not fitted")
        
    def retrieve_similar(self, query_text, top_k=5):
        """Retrieve top-k similar articles using cosine similarity"""
        if not self.is_ready():
            print("RAG index not ready. Rebuilding...")
            if not self.load_or_build_index(force_rebuild=True):
                return []
        
        try:
            # Vectorize query - must use the fitted vectorizer
            query_vector = self.vectorizer.transform([query_text])
            
            # Compute similarities
            similarities = cosine_similarity(query_vector, self.vectors)[0]
            
            # Get top-k indices
            top_indices = np.argsort(similarities)[::-1][:min(top_k, len(self.articles))]
            
            # Format results
            results = []
            for idx in top_indices:
                sim_score = float(similarities[idx])
                if sim_score > 0.01:  # Very low threshold
                    article = self.articles[int(idx)]
                    results.append({
                        "title": article["title"],
                        "text": article["text"][:300],
                        "label": article["label"],
                        "subject": article["subject"],
                        "similarity_score": sim_score
                    })
            
            return results
        except Exception as e:
            print(f"Error retrieving similar articles: {e}")
            return []


# Global RAG instance
rag_system = None

def initialize_rag():
    """Initialize RAG system"""
    global rag_system
    try:
        rag_system = LightweightRAG()
        success = rag_system.load_or_build_index()
        return rag_system if success else None
    except Exception as e:
        print(f"Failed to initialize RAG: {e}")
        return None

def get_rag():
    """Get RAG instance"""
    global rag_system
    if rag_system is None:
        initialize_rag()
    return rag_system
