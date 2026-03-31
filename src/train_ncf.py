import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import Embedding, Flatten, Dense, Concatenate, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Load data
df = pd.read_csv("data/ratings.csv")

# Encode user and movie IDs
user_encoder = LabelEncoder()
movie_encoder = LabelEncoder()

df['user'] = user_encoder.fit_transform(df['userId'])
df['movie'] = movie_encoder.fit_transform(df['movieId'])

num_users = df['user'].nunique()
num_movies = df['movie'].nunique()

# Model
user_input = Input(shape=(1,))
movie_input = Input(shape=(1,))

user_embedding = Embedding(num_users, 50)(user_input)
movie_embedding = Embedding(num_movies, 50)(movie_input)

user_vec = Flatten()(user_embedding)
movie_vec = Flatten()(movie_embedding)

x = Concatenate()([user_vec, movie_vec])

x = Dense(128, activation='relu')(x)
x = Dense(64, activation='relu')(x)
output = Dense(1)(x)

model = Model([user_input, movie_input], output)
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# Train
model.fit(
    [df['user'], df['movie']],
    df['rating'],
    epochs=5,
    batch_size=256
)

# Save model
model.save("models/ncf_model.h5")

# Save encoders (VERY IMPORTANT)
import pickle

with open("models/user_encoder.pkl", "wb") as f:
    pickle.dump(user_encoder, f)

with open("models/movie_encoder.pkl", "wb") as f:
    pickle.dump(movie_encoder, f)

print("✅ Model and encoders saved successfully!")