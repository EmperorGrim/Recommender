import numpy as np
import pandas as pd
import pickle
import os
from tensorflow.keras.models import load_model

# ---------- PATH SETUP ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(BASE_DIR, "data", "ratings.csv")
model_path = os.path.join(BASE_DIR, "models", "ncf_model.keras")
user_enc_path = os.path.join(BASE_DIR, "models", "user_encoder.pkl")
movie_enc_path = os.path.join(BASE_DIR, "models", "movie_encoder.pkl")

# ---------- LOAD DATA ----------
df = pd.read_csv(data_path)

# ---------- LOAD MODEL ----------
print("🚀 Loading model...")
model = load_model(model_path, compile=False)
print("✅ Model loaded successfully")
# ---------- LOAD ENCODERS ----------
with open(user_enc_path, "rb") as f:
    user_encoder = pickle.load(f)

with open(movie_enc_path, "rb") as f:
    movie_encoder = pickle.load(f)

# ---------- ENCODE DATA ----------
df['user'] = user_encoder.transform(df['userId'])
df['movie'] = movie_encoder.transform(df['movieId'])


# ---------- HYBRID SCORE (currently only CF) ----------
def hybrid(user_id, movie_id):
    try:
        user = user_encoder.transform([user_id])[0]
        movie = movie_encoder.transform([movie_id])[0]

        pred = model.predict(
            [np.array([user]), np.array([movie])],
            verbose=0
        )

        return float(pred[0][0])

    except:
        return 0


# ---------- GET TOP K ----------
def get_top(user_id, k=10):

    if user_id not in df['userId'].values:
        return []

    # Encode user
    user_encoded = user_encoder.transform([user_id])[0]

    # All movies
    movies = df['movieId'].unique()

    # Encode all movies at once
    movie_encoded = movie_encoder.transform(movies)

    # Create user array
    user_array = np.full(len(movies), user_encoded)

    # 🔥 Batch prediction (FAST)
    preds = model.predict([user_array, movie_encoded], verbose=0).flatten()

    # Combine
    scores = list(zip(movies, preds))

    # Sort
    scores.sort(key=lambda x: x[1], reverse=True)

    return [m[0] for m in scores[:k]]