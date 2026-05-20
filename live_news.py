"""
Live News Fetching and Matching Module
Fetches trending news from multiple sources and matches against verification database
"""
import requests
import json
from datetime import datetime, timedelta
import re
from urllib.parse import quote

class LiveNewsFetcher:
    """Fetch live news from multiple sources"""
    
    def __init__(self):
        self.sources = []
        self.timeout = 5
        
    def fetch_from_gnews(self, query="", limit=5):
        """
        Fetch from GNews API (free tier, no key required for basic usage)
        """
        try:
            if query:
                url = f"https://gnews.io/api/v4/search?q={quote(query)}&lang=en&max=5"
            else:
                url = "https://gnews.io/api/v4/top-news?lang=en&max=5"
            
            response = requests.get(url, timeout=self.timeout)
            if response.status_code == 200:
                articles = []
                for item in response.json().get('articles', []):
                    articles.append({
                        'title': item.get('title', ''),
                        'text': item.get('description', '') + ' ' + item.get('content', ''),
                        'source': item.get('source', {}).get('name', 'GNews'),
                        'url': item.get('url', ''),
                        'published_at': item.get('publishedAt', ''),
                        'image': item.get('image', ''),
                        'is_verified_source': True,
                        'source_type': 'Live News'
                    })
                return articles
        except Exception as e:
            print(f"GNews error: {e}")
        
        return []
    
    def fetch_from_newsdata(self, query="", limit=5):
        """
        Fetch from NewsData.io (free tier available)
        """
        try:
            if query:
                url = f"https://newsdata.io/api/1/news?q={quote(query)}&language=en&limit=5"
            else:
                url = "https://newsdata.io/api/1/news?language=en&limit=5"
            
            response = requests.get(url, timeout=self.timeout)
            if response.status_code == 200:
                articles = []
                for item in response.json().get('results', []):
                    articles.append({
                        'title': item.get('title', ''),
                        'text': item.get('description', '') or item.get('content', ''),
                        'source': item.get('source_id', 'NewsData'),
                        'url': item.get('link', ''),
                        'published_at': item.get('pubDate', ''),
                        'image': item.get('image_url', ''),
                        'is_verified_source': True,
                        'source_type': 'Live News'
                    })
                return articles
        except Exception as e:
            print(f"NewsData error: {e}")
        
        return []

    def search_live_news(self, query):
        """
        Search for news across multiple live sources matching the query
        """
        results = []
        
        # Try GNews
        gnews_results = self.fetch_from_gnews(query=query, limit=3)
        results.extend(gnews_results)
        
        # Try NewsData
        newsdata_results = self.fetch_from_newsdata(query=query, limit=3)
        results.extend(newsdata_results)
        
        # Deduplicate by title
        seen = set()
        unique_results = []
        for article in results:
            title = article.get('title', '').lower()
            if title not in seen and title:
                seen.add(title)
                unique_results.append(article)
        
        return unique_results[:5]  # Return top 5

    def get_fallback_trending(self):
        """Fallback trending topics when API is unavailable"""
        return [
            {
                'title': 'Government Announces New Climate Initiative',
                'text': 'Federal officials announced a comprehensive climate action plan focused on renewable energy investments and emissions reduction.',
                'source': 'Demo',
                'category': 'politics',
                'is_live': False,
                'source_type': 'Demo'
            },
            {
                'title': 'Tech Company Reports Record Quarterly Earnings',
                'text': 'Major technology firm announces record-breaking financial results with 35% year-over-year growth.',
                'source': 'Demo',
                'category': 'business',
                'is_live': False,
                'source_type': 'Demo'
            },
            {
                'title': 'Scientists Discover Breakthrough Medical Treatment',
                'text': 'Research team confirms new treatment approach showing 75% success rate in clinical trials.',
                'source': 'Demo',
                'category': 'health',
                'is_live': False,
                'source_type': 'Demo'
            },
            {
                'title': 'Major Sports Event Championship Results',
                'text': 'Historic victory as team wins championship. Thousands celebrate in streets.',
                'source': 'Demo',
                'category': 'sports',
                'is_live': False,
                'source_type': 'Demo'
            },
            {
                'title': 'University Research Findings Published',
                'text': 'Leading university publishes peer-reviewed research showing significant findings in physics.',
                'source': 'Demo',
                'category': 'science',
                'is_live': False,
                'source_type': 'Demo'
            },
        ]
    
    def fetch_news(self, api_key=None):
        """Fetch trending news from available sources"""
        articles = self.get_fallback_trending()
        return articles


class NewsVerifier:
    """Verify live news against database and live sources"""
    
    def __init__(self, rag_system):
        """
        Initialize with RAG system for matching
        rag_system: LightweightRAG instance
        """
        self.rag = rag_system
        self.fetcher = LiveNewsFetcher()
    
    def verify_with_live_sources(self, article_text, article_title=""):
        """
        Verify an article by:
        1. Matching against database
        2. Searching for similar stories in live news
        3. Cross-referencing sources
        
        Returns comprehensive verification data
        """
        if not self.rag or not self.rag.is_ready():
            return {
                'error': 'RAG system not ready',
                'title': article_title,
            }
        
        # Extract key phrases from article for searching
        search_query = self._extract_key_phrases(article_title or article_text)
        
        # 1. Match against historical database
        similar_historical = self.rag.retrieve_similar(article_text, top_k=5)
        
        # 2. Search live news sources
        live_matches = []
        if search_query:
            try:
                live_matches = self.fetcher.search_live_news(search_query)
            except Exception as e:
                print(f"Error fetching live news: {e}")
        
        # 3. Count matches
        historical_real_count = sum(1 for a in similar_historical if a.get('label') == 'Real')
        historical_fake_count = sum(1 for a in similar_historical if a.get('label') == 'Fake')
        
        # 4. Calculate verification scores
        historical_score = self._calculate_score(historical_real_count, historical_fake_count)
        live_score = 0.5 + (len(live_matches) * 0.1)  # More live matches = higher confidence
        
        # 5. Overall verdict
        combined_score = (historical_score + live_score) / 2
        
        if combined_score >= 0.70:
            verdict = '✅ LIKELY REAL'
        elif combined_score <= 0.30:
            verdict = '🚨 LIKELY FAKE'
        else:
            verdict = '⚠️ INCONCLUSIVE'
        
        return {
            'title': article_title or article_text[:100],
            'input_text': article_text[:300],
            'historical_database': {
                'similar_articles': similar_historical,
                'real_count': int(historical_real_count),
                'fake_count': int(historical_fake_count),
                'score': float(round(historical_score, 2))
            },
            'live_sources': {
                'matching_articles': live_matches,
                'count': len(live_matches),
                'score': float(round(live_score, 2))
            },
            'verification': {
                'combined_score': float(round(combined_score, 2)),
                'verdict': verdict,
                'confidence': f"{int(combined_score * 100)}%"
            }
        }
    
    def _extract_key_phrases(self, text):
        """Extract key phrases for live news search"""
        # Simple extraction - take first 50 characters or first meaningful phrase
        phrases = text.split()[:5]  # First 5 words
        return ' '.join(phrases).strip()
    
    def _calculate_score(self, real_count, fake_count):
        """Calculate verification score from counts"""
        total = real_count + fake_count
        if total == 0:
            return 0.5
        return real_count / total
    
    def verify_news(self, news_article, top_k=5):
        """
        Verify a news article by matching against database
        
        Returns:
            {
                'title': str,
                'input_text': str,
                'similar_articles': list,
                'real_count': int,
                'fake_count': int,
                'verification_score': float (0-1),
                'verdict': 'LIKELY REAL' | 'INCONCLUSIVE' | 'LIKELY FAKE'
            }
        """
        if not self.rag or not self.rag.is_ready():
            return {
                'error': 'RAG system not ready',
                'title': news_article.get('title', ''),
            }
        
        # Get similar articles from database
        text = news_article.get('title', '') + ' ' + news_article.get('text', '')
        similar = self.rag.retrieve_similar(text, top_k=top_k)
        
        # Count real vs fake matches
        real_count = sum(1 for a in similar if a.get('label') == 'Real')
        fake_count = sum(1 for a in similar if a.get('label') == 'Fake')
        
        # Calculate verification score (0-1)
        total = real_count + fake_count
        if total == 0:
            verification_score = 0.5  # No matches = inconclusive
            verdict = 'INCONCLUSIVE'
        else:
            real_ratio = real_count / total
            verification_score = real_ratio
            
            if real_ratio >= 0.7:
                verdict = '✅ LIKELY REAL'
            elif real_ratio <= 0.3:
                verdict = '🚨 LIKELY FAKE'
            else:
                verdict = '⚠️ INCONCLUSIVE'
        
        return {
            'title': news_article.get('title', ''),
            'input_text': text[:300],
            'similar_articles': similar,
            'real_count': int(real_count),
            'fake_count': int(fake_count),
            'verification_score': float(round(verification_score, 2)),
            'verdict': verdict,
            'source': news_article.get('source', 'Unknown'),
            'published_at': news_article.get('published_at', '')
        }
    
    def verify_trending(self, news_articles, top_k=3):
        """
        Verify multiple trending articles
        
        Returns list of verified articles
        """
        results = []
        for article in news_articles[:5]:  # Limit to top 5
            verified = self.verify_news(article, top_k=top_k)
            results.append(verified)
        
        return results


def get_news_fetcher():
    """Factory function to get fetcher instance"""
    return LiveNewsFetcher()


def get_verifier(rag_system):
    """Factory function to get verifier instance"""
    return NewsVerifier(rag_system)
