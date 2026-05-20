// Get DOM elements
const newsInput = document.getElementById('news-input');
const checkButton = document.getElementById('check-button');
const charCount = document.getElementById('char-count');
const wordCount = document.getElementById('word-count');
const resultsContainer = document.getElementById('results-container');
const resultCard = document.getElementById('result-card');
const errorContainer = document.getElementById('error-container');
const loading = document.getElementById('loading');
const realCount = document.getElementById('real-count');
const fakeCount = document.getElementById('fake-count');

// Update character and word count
newsInput.addEventListener('input', () => {
    const text = newsInput.value;
    charCount.textContent = text.length;
    wordCount.textContent = text.trim().split(/\s+/).filter(w => w).length;
});

// Check News button click handler
checkButton.addEventListener('click', async () => {
    const text = newsInput.value.trim();

    if (!text) {
        showError('Please enter some text to analyze. The article cannot be empty.');
        return;
    }

    // Show loading indicator
    loading.style.display = 'flex';
    resultsContainer.style.display = 'none';
    errorContainer.style.display = 'none';

    try {
        // Make API call
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ text: text }),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'An error occurred');
        }

        // Display results
        displayResults(data);
        updateStats(data.stats);

    } catch (error) {
        showError(error.message);
    } finally {
        loading.style.display = 'none';
    }
});

// Display prediction results
function displayResults(data) {
    const isReal = data.is_real;
    const prediction = data.prediction;
    const confidence = data.confidence;
    const message = data.message;

    // Create result card
    resultCard.innerHTML = `
        <div>${isReal ? '✅ REAL NEWS' : '🚨 FAKE NEWS'}</div>
        <div class="confidence-text">Confidence: ${confidence.toFixed(1)}%</div>
    `;

    // Set card styling
    resultCard.className = `result-card ${isReal ? 'result-real' : 'result-fake'}`;

    // Update result info
    document.getElementById('predicted-class').textContent = prediction;
    document.getElementById('confidence-score').textContent = `${confidence.toFixed(1)}%`;

    // Update message
    const messageBox = document.getElementById('result-message');
    messageBox.textContent = message;
    messageBox.className = `message-box ${isReal ? 'message-success' : 'message-error'}`;

    // Display similar articles if available
    if (data.similar_articles && data.similar_articles.length > 0) {
        displaySimilarArticles(data.similar_articles);
    }
    
    // Show live verification button
    showLiveVerificationButton();

    // Show results
    resultsContainer.style.display = 'block';
    errorContainer.style.display = 'none';
}

function showLiveVerificationButton() {
    // Add a button to verify against live sources
    const liveVerifyBtn = document.createElement('button');
    liveVerifyBtn.className = 'btn-check';
    liveVerifyBtn.style.marginTop = '1rem';
    liveVerifyBtn.textContent = '🌐 Verify Against Live News Sources';
    liveVerifyBtn.onclick = verifyAgainstLiveSources;
    
    const resultsDetails = document.querySelector('.results-details');
    if (resultsDetails) {
        const existingBtn = resultsDetails.querySelector('.live-verify-btn');
        if (existingBtn) existingBtn.remove();
        
        const wrapper = document.createElement('div');
        wrapper.className = 'live-verify-btn';
        wrapper.appendChild(liveVerifyBtn);
        resultsDetails.appendChild(wrapper);
    }
}

async function verifyAgainstLiveSources() {
    const text = newsInput.value.trim();
    
    if (!text) {
        showError('No article text to verify');
        return;
    }
    
    loading.style.display = 'flex';
    loading.querySelector('p').textContent = '🌐 Verifying against live news sources...';
    
    try {
        const response = await fetch('/api/verify-with-sources', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ 
                text: text,
                title: document.getElementById('predicted-class').textContent || ''
            }),
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Verification failed');
        }
        
        displayLiveSourceVerification(data);
    } catch (error) {
        showError('Live verification error: ' + error.message);
    } finally {
        loading.style.display = 'none';
    }
}

// Display similar articles from RAG
function displaySimilarArticles(articles) {
    const similarSection = document.getElementById('similar-section');
    const similarContainer = document.getElementById('similar-articles');
    
    if (articles.length === 0) {
        similarSection.style.display = 'none';
        return;
    }

    let articlesHTML = '';
    articles.forEach((article, index) => {
        const isReal = article.label === 'Real';
        articlesHTML += `
            <div class="similar-article-card">
                <span class="article-label ${isReal ? 'article-label-real' : 'article-label-fake'}">
                    ${article.label}
                </span>
                <div class="article-title">${article.title}</div>
                <div class="article-preview">${article.text.substring(0, 150)}...</div>
                <div class="article-similarity">
                    📊 Similarity: <span class="similarity-score">${(article.similarity_score * 100).toFixed(1)}%</span>
                </div>
            </div>
        `;
    });

    similarContainer.innerHTML = articlesHTML;
    similarSection.style.display = 'block';
}

// Show error message
function showError(errorMsg) {
    errorContainer.textContent = '⚠️ ' + errorMsg;
    errorContainer.style.display = 'block';
    resultsContainer.style.display = 'none';
}

// Update statistics
function updateStats(stats) {
    realCount.textContent = stats.real;
    fakeCount.textContent = stats.fake;
}

// Load initial stats on page load
window.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch('/api/stats');
        const stats = await response.json();
        updateStats(stats);
        setupLiveNewsHandler();
    } catch (error) {
        console.error('Failed to load stats:', error);
    }
});

// Live News Functionality
function setupLiveNewsHandler() {
    const loadTrendingBtn = document.getElementById('load-trending-btn');
    if (loadTrendingBtn) {
        loadTrendingBtn.addEventListener('click', loadAndVerifyTrendingNews);
    }
}

async function loadAndVerifyTrendingNews() {
    const resultsContainer = document.getElementById('results-container');
    const liveNewsSection = document.getElementById('live-news-section');
    const trendingResults = document.getElementById('trending-results');
    const loadBtn = document.getElementById('load-trending-btn');
    
    // Show loading state
    loadBtn.disabled = true;
    loadBtn.textContent = '⏳ Loading trending news...';
    liveNewsSection.style.display = 'block';
    trendingResults.innerHTML = '<p style="color: #666;">Loading and verifying trending news articles...</p>';
    
    try {
        const response = await fetch('/api/verify-trending');
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to fetch trending news');
        }
        
        displayTrendingResults(data.results);
    } catch (error) {
        trendingResults.innerHTML = `<div class="error-container">⚠️ ${error.message}</div>`;
    } finally {
        loadBtn.disabled = false;
        loadBtn.textContent = '📡 Load Trending News';
    }
}

function displayTrendingResults(results) {
    const trendingResults = document.getElementById('trending-results');
    
    if (!results || results.length === 0) {
        trendingResults.innerHTML = '<p>No articles available</p>';
        return;
    }
    
    let html = '';
    results.forEach((article, index) => {
        const isReal = article.verdict.includes('REAL');
        const verdictColor = isReal ? '#10b981' : article.verdict.includes('INCONCLUSIVE') ? '#f59e0b' : '#ef4444';
        
        html += `
            <div class="trending-article-card" style="border-left: 4px solid ${verdictColor};">
                <div class="trending-header">
                    <div style="flex: 1;">
                        <h4>${article.title}</h4>
                        <small style="color: #666;">Source: ${article.source || 'Unknown'}</small>
                    </div>
                    <div class="trending-verdict" style="background: ${verdictColor}33; color: ${verdictColor}; padding: 0.5rem 1rem; border-radius: 4px;">
                        ${article.verdict}
                    </div>
                </div>
                
                <div class="trending-stats">
                    <div class="stat-badge" style="background: #10b98133;">
                        ✅ Real matches: <strong>${article.real_count}</strong>
                    </div>
                    <div class="stat-badge" style="background: #ef444433;">
                        🚨 Fake matches: <strong>${article.fake_count}</strong>
                    </div>
                    <div class="stat-badge" style="background: #6b7280;">
                        🎯 Confidence: <strong>${(article.verification_score * 100).toFixed(0)}%</strong>
                    </div>
                </div>
                
                <div class="similar-articles-mini">
                    <p style="font-size: 0.85em; color: #666; margin-bottom: 0.5rem;">Similar articles in database:</p>
                    ${article.similar_articles && article.similar_articles.length > 0 ? article.similar_articles.map(sim => `
                        <div style="font-size: 0.8em; padding: 0.5rem; background: #f3f4f6; border-radius: 4px; margin-bottom: 0.5rem;">
                            <span style="color: ${sim.label === 'Real' ? '#10b981' : '#ef4444'};">●</span> ${sim.title.substring(0, 80)}...
                        </div>
                    `).join('') : '<p style="font-size: 0.85em; color: #999;">No similar articles found</p>'}
                </div>
            </div>
        `;
    });
    
    trendingResults.innerHTML = html;
}

function displayLiveSourceVerification(data) {
    // Create comprehensive verification view
    const verificationHtml = `
        <div class="live-source-verification">
            <h3>🌐 Live Source Verification Results</h3>
            
            <div class="verification-grid">
                <!-- Historical Database -->
                <div class="verification-column">
                    <div class="verification-header">
                        <h4>📚 Historical Database</h4>
                        <div class="verification-score" style="background: #3b82f633;">
                            ${data.historical_database.score * 100 | 0}%
                        </div>
                    </div>
                    
                    <div class="verification-stats">
                        <div class="stat-item">
                            <span class="stat-label">✅ Real matches:</span>
                            <span class="stat-value">${data.historical_database.real_count}</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">🚨 Fake matches:</span>
                            <span class="stat-value">${data.historical_database.fake_count}</span>
                        </div>
                    </div>
                    
                    <div class="similar-articles-list">
                        <p style="font-size: 0.85em; font-weight: 600; margin-bottom: 0.5rem;">Top matches:</p>
                        ${data.historical_database.similar_articles.slice(0, 3).map(article => `
                            <div class="article-match">
                                <span style="color: ${article.label === 'Real' ? '#10b981' : '#ef4444'};">● ${article.label}</span>
                                <small>${article.title.substring(0, 60)}...</small>
                            </div>
                        `).join('')}
                    </div>
                </div>
                
                <!-- Live News Sources -->
                <div class="verification-column">
                    <div class="verification-header">
                        <h4>🌐 Live News Sources</h4>
                        <div class="verification-score" style="background: #1fd1c533;">
                            ${data.live_sources.score * 100 | 0}%
                        </div>
                    </div>
                    
                    <div class="verification-stats">
                        <div class="stat-item">
                            <span class="stat-label">📡 Found reports:</span>
                            <span class="stat-value">${data.live_sources.count}</span>
                        </div>
                        <div class="stat-item">
                            <span class="stat-label">Sources checked:</span>
                            <span class="stat-value">GNews, NewsData</span>
                        </div>
                    </div>
                    
                    <div class="similar-articles-list">
                        <p style="font-size: 0.85em; font-weight: 600; margin-bottom: 0.5rem;">Matching articles:</p>
                        ${data.live_sources.matching_articles.length > 0 ? data.live_sources.matching_articles.slice(0, 3).map(article => `
                            <div class="article-match">
                                <span style="color: #1fd1c5;">📰 ${article.source}</span>
                                <small>${article.title.substring(0, 60)}...</small>
                            </div>
                        `).join('') : '<p style="font-size: 0.85em; color: #999;">No matching articles in live sources</p>'}
                    </div>
                </div>
            </div>
            
            <!-- Combined Verdict -->
            <div class="combined-verdict" style="background: ${data.verification.combined_score >= 0.70 ? '#10b98133' : data.verification.combined_score <= 0.30 ? '#ef444433' : '#f59e0b33'}; border-left: 4px solid ${data.verification.combined_score >= 0.70 ? '#10b981' : data.verification.combined_score <= 0.30 ? '#ef4444' : '#f59e0b'};">
                <h4>Final Verdict</h4>
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <div style="font-size: 1.2em; font-weight: 700; margin: 0.5rem 0;">
                            ${data.verification.verdict}
                        </div>
                        <small style="color: #666;">Combined confidence score</small>
                    </div>
                    <div style="font-size: 2em; font-weight: 700; color: ${data.verification.combined_score >= 0.70 ? '#10b981' : data.verification.combined_score <= 0.30 ? '#ef4444' : '#f59e0b'};">
                        ${data.verification.confidence}
                    </div>
                </div>
            </div>
        </div>
    `;
    
    // Insert after similar articles section
    const similarSection = document.getElementById('similar-section');
    let existingVerification = document.querySelector('.live-source-verification');
    if (existingVerification) existingVerification.remove();
    
    const verificationDiv = document.createElement('div');
    verificationDiv.innerHTML = verificationHtml;
    
    if (similarSection) {
        similarSection.parentNode.insertBefore(verificationDiv, similarSection.nextSibling);
    } else {
        resultsContainer.appendChild(verificationDiv);
    }
}
