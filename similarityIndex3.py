from fastapi import FastAPI
from pydantic import BaseModel
import requests
import numpy as np
import faiss
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.cluster import DBSCAN
from datetime import datetime
from math import radians, sin, cos, sqrt, atan2
import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_KEY")
API_URL = os.getenv("API_URL")

headers = {
    "x-api-key": API_KEY
}

app = FastAPI()

# Haversine distance for location proximity (in kilometers)
def haversine_distance(point1, point2):
    lat1, lon1 = point1
    lat2, lon2 = point2
    R = 6371.0  # Earth's radius in km
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

# Temporal relevance
def temporal_relevance(post_type, created_at, start_time, end_time, current_time):
    if isinstance(created_at, str):
        if created_at:
            created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        else:
            created_at = None
    if isinstance(start_time, str):
        if start_time:
            start_time = datetime.fromisoformat(start_time.replace("Z", "+00:00"))
        else:
            start_time = None
    if isinstance(end_time, str):
        if end_time:
            end_time = datetime.fromisoformat(end_time.replace("Z", "+00:00"))
        else:
            end_time = None
    
    if post_type == "generalactivity" and created_at:
        days_since = (current_time - created_at).days
        return np.exp(-days_since / 30.0)
    elif post_type == "plannedactivity" and start_time and current_time < start_time:
        days_until = (start_time - current_time).days
        return np.exp(-days_until / 7.0)
    elif post_type == "liveactivity" and start_time and end_time and start_time <= current_time <= end_time:
        hours_since_start = (current_time - start_time).total_seconds() / 3600
        return np.exp(-hours_since_start / 24.0)
    return 0.0

# Load user and post data from APIs
def load_data():
    user_url = f"{API_URL}/allUsers"
    post_url = f"{API_URL}/posts/allPosts"
    
    user_response = requests.get(user_url, headers=headers)
    post_response = requests.get(post_url, headers=headers)
    
    if user_response.status_code != 200 or post_response.status_code != 200:
        raise Exception("Failed to fetch data from APIs.")
    
    user_profiles = user_response.json()["users"]
    post_profiles = post_response.json()["posts"]
    
    # Extract all unique activity tag IDs
    all_tags = set()
    for user in user_profiles:
        all_tags.update(str(tag) for tag in (user.get("user_activities", []) or []))
    for post in post_profiles:
        tags = post.get("activity_tags", []) or []
        for tag_group in tags:
            if isinstance(tag_group, dict):
                all_tags.update(str(subcat["id"]) for subcat in tag_group.get("subcategories", []))

    mlb = MultiLabelBinarizer(classes=list(all_tags))
    mlb.fit([all_tags])
    
    # Process users
    user_ids = [user["userId"] for user in user_profiles]
    user_interests = [[str(tag) for tag in (user.get("user_activities", []) or [])] for user in user_profiles]
    def safe_float(val):
        try:
            return float(val)
        except (TypeError, ValueError):
            return 0.0
    user_locations = [(safe_float(user.get("latitude", 0.0)), safe_float(user.get("longitude", 0.0))) for user in user_profiles]
    user_features = mlb.transform(user_interests)
    
    # Process posts
    post_ids = [post["post_id"] for post in post_profiles]
    post_types = [post["post_type"] for post in post_profiles]
    post_tags = [
        [
            str(subcat["id"])
            for tag_group in (post.get("activity_tags", []) or [])
            if isinstance(tag_group, dict)
            for subcat in tag_group.get("subcategories", [])
        ]
        for post in post_profiles
    ]
    post_locations = [(safe_float(post.get("latitude", 0.0)), safe_float(post.get("longitude", 0.0))) for post in post_profiles]
    post_timestamps = [(post.get("createdAt", ""), post.get("start_time", ""), post.get("end_time", "")) for post in post_profiles]
    post_features = mlb.transform(post_tags)
    
    # Normalize locations for embeddings
    user_locations_np = np.array(user_locations)
    post_locations_np = np.array(post_locations)
    user_locations_normalized = np.clip(user_locations_np / [90, 180], -1, 1)
    post_locations_normalized = np.clip(post_locations_np / [90, 180], -1, 1)
    
    # DBSCAN clustering on raw lat/lon using Haversine distance
    all_locations = np.vstack([user_locations_np, post_locations_np])
    all_locations_rad = np.radians(all_locations)
    db = DBSCAN(eps=50/6371.0, min_samples=2, metric=haversine_distance).fit(all_locations_rad)
    labels = db.labels_
    user_clusters = labels[:len(user_locations)]
    post_clusters = labels[len(user_locations):]
    
    # Create post embeddings with temporal relevance
    current_time = datetime.now().astimezone()
    post_embeddings = []
    for i in range(len(post_ids)):
        temporal_rel = temporal_relevance(post_types[i], post_timestamps[i][0], post_timestamps[i][1], post_timestamps[i][2], current_time)
        embedding = np.concatenate([post_features[i], post_locations_normalized[i], [temporal_rel]])
        post_embeddings.append(embedding)
    post_embeddings = np.array(post_embeddings).astype(np.float32)
    
    # Create user embeddings (add dummy temporal value to match post embedding shape)
    user_embeddings = []
    for i in range(len(user_ids)):
        embedding = np.concatenate([user_features[i], user_locations_normalized[i], [0.0]])
        user_embeddings.append(embedding)
    user_embeddings = np.array(user_embeddings).astype(np.float32)
    
    return user_ids, user_embeddings, user_locations_np, user_clusters, post_ids, post_embeddings, post_locations_np, post_clusters, post_types, post_timestamps, all_tags

# Request schema
class SimilarRequest(BaseModel):
    user_id: str
    top_k: int = 5

# Endpoint to get similar posts
@app.post("/recommend")
def recommend_posts(req: SimilarRequest):
    user_ids, user_embeddings, user_locations, user_clusters, post_ids, post_embeddings, post_locations, post_clusters, post_types, post_timestamps, all_tags = load_data()
    
    try:
        idx = user_ids.index(req.user_id)
    except ValueError:
        return {"error": f"User ID '{req.user_id}' not found."}
    
    user_cluster = user_clusters[idx]
    user_embedding = user_embeddings[idx]
    user_loc = user_locations[idx]
    
    # Filter posts in the same cluster
    cluster_mask = post_clusters == user_cluster
    if not np.any(cluster_mask):
        return []
    
    # Build FAISS index for posts in the same cluster
    cluster_post_indices = np.where(cluster_mask)[0]
    cluster_post_embeddings = post_embeddings[cluster_post_indices]
    dim = cluster_post_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(cluster_post_embeddings)
    
    # Query for top-k posts
    query_vector = user_embedding.reshape(1, -1)
    distances, indices = index.search(query_vector, req.top_k)
    
    results = []
    for dist, i in zip(distances[0], indices[0]):
        post_idx = cluster_post_indices[i]  # Map back to original post index
        post_id = post_ids[post_idx]
        post_type = post_types[post_idx]
        post_loc = post_locations[post_idx]
        created_at, start_time, end_time = post_timestamps[post_idx]
        temporal_rel = temporal_relevance(post_type, created_at, start_time, end_time, datetime.now().astimezone())
        post_embedding = post_embeddings[post_idx]
        has_common_tag = np.any(user_embedding[:len(all_tags)].astype(bool) & post_embedding[:len(all_tags)].astype(bool))

        if has_common_tag and temporal_rel > 0.1:
            similarity_score = round(float(dist), 4)
            distance_km = haversine_distance(user_loc, post_loc)
            results.append({
                "post_id": post_id,
                "post_type": post_type,
                "similarity": similarity_score,
                "location": post_loc.tolist(),
                "tags": [tag for tag, val in zip(all_tags, post_embedding[:len(all_tags)]) if val > 0],
                "has_common_tag": bool(has_common_tag),
                "temporal_rel": float(temporal_rel),
                "distance_km": round(float(distance_km), 2)
            })
    
    return results

# Entry point for Uvicorn
if __name__ == "__main__":
    uvicorn.run(
        "similarityIndex3:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        reload=True
    )