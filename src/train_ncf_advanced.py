import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, Flatten, Dense, Multiply, Concatenate
from tensorflow.keras.models import Model

# Load data
df = pd.read_csv("data/ratings.csv")

# Encode
user_encoder = LabelEncoder()
movie_encoder = LabelEncoder()

df['user'] = user_encoder.fit_transform(df['userId'])
df['movie'] = movie_encoder.fit_transform(df['movieId'])

num_users = df['user'].nunique()
num_movies = df['movie'].nunique()

# Inputs
user_input = Input(shape=(1,))
movie_input = Input(shape=(1,))

# ---------- GMF ----------
user_embedding_gmf = Embedding(num_users, 50)(user_input)
movie_embedding_gmf = Embedding(num_movies, 50)(movie_input)

user_vec_gmf = Flatten()(user_embedding_gmf)
movie_vec_gmf = Flatten()(movie_embedding_gmf)

gmf = Multiply()([user_vec_gmf, movie_vec_gmf])

# ---------- MLP ----------
user_embedding_mlp = Embedding(num_users, 50)(user_input)
movie_embedding_mlp = Embedding(num_movies, 50)(movie_input)

user_vec_mlp = Flatten()(user_embedding_mlp)
movie_vec_mlp = Flatten()(movie_embedding_mlp)

mlp = Concatenate()([user_vec_mlp, movie_vec_mlp])

mlp = Dense(128, activation='relu')(mlp)
mlp = Dense(64, activation='relu')(mlp)

# ---------- Combine ----------
combined = Concatenate()([gmf, mlp])

output = Dense(1)(combined)

model = Model([user_input, movie_input], output)
model.compile(optimizer='adam', loss='mse')

# Train
model.fit(
    [df['user'], df['movie']],
    df['rating'],
    epochs=5,
    batch_size=256
)

# Save
model.save("models/ncf_model.keras")

# Save encoders
with open("models/user_encoder.pkl", "wb") as f:
    pickle.dump(user_encoder, f)

with open("models/movie_encoder.pkl", "wb") as f:
    pickle.dump(movie_encoder, f)

print("✅ Advanced model saved!")