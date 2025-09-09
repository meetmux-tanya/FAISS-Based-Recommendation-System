Activity Recommendation System

Overview:
This FastAPI-based recommendation system matches users to activity posts based on tag similarity, location proximity (50 km), and post recency. It fetches data from APIs, uses DBSCAN for clustering, FAISS for similarity search, and weighted scoring (activity: 0.45, location: 0.30, recency: 0.25) with activity type weights (live: 0.50, planned: 0.30, general: 0.20).
Features

- Endpoint: POST /recommend accepts user_id and top_k (default 5).
- Data: Fetches user/post data from APIs (allUsers, posts/allPosts).
- Clustering: DBSCAN groups users/posts within 50 km; noise points reassigned to nearest cluster.
- Scoring: Weighted similarity (Jaccard for tags, normalized Haversine distance, recency with type weights).
- Output: Returns post_id, post_type, similarity, component scores, location, tags, distance_km.

Setup

Install Dependencies:pip install fastapi uvicorn requests numpy faiss-cpu scikit-learn python-dotenv


Configure Environment:
Create .env file with:API_KEY=your_api_key
API_URL=your_api_url




Run Server:uvicorn similarityIndex:app --host 0.0.0.0 --port 8000 --reload



Usage

Request (e.g., via Postman):
Method: POST
URL: http://localhost:8000/recommend
Headers: Content-Type: application/json, x-api-key: your_api_key
Body:{
    "user_id": "ZMF1QCQ85AD7B",
    "top_k": 5
}




Response:[
    {
        "post_id": "post123",
        "post_type": "liveactivity",
        "similarity": 0.7125,
        "activity_score": 0.6667,
        "location_score": 0.9500,
        "recency_score": 0.4750,
        "location": [19.0, 72.8],
        "tags": ["7", "8"],
        "distance_km": 5.00
    }
]
