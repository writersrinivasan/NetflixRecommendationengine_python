# Netflix Recommendation Engine - Sample Data Generator
# Run this script to generate sample data files for the application

import pandas as pd
import numpy as np
import os

def generate_sample_data():
    """Generate sample datasets for the application"""
    
    # Create data directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
    
    np.random.seed(42)
    
    # Generate sample movies data
    genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller', 'Documentary']
    n_movies = 1000
    
    movies_data = {
        'movie_id': range(1, n_movies + 1),
        'title': [f"Movie Title {i}" for i in range(1, n_movies + 1)],
        'genre': np.random.choice(genres, n_movies),
        'release_year': np.random.randint(1990, 2024, n_movies),
        'duration': np.random.normal(105, 20, n_movies).astype(int),
        'budget': np.random.lognormal(15, 1, n_movies).astype(int),
        'director': [f"Director {i % 100}" for i in range(n_movies)]
    }
    
    movies_df = pd.DataFrame(movies_data)
    movies_df.to_csv('data/movies.csv', index=False)
    
    # Generate sample users data
    n_users = 5000
    
    users_data = {
        'user_id': range(1, n_users + 1),
        'age': np.random.randint(18, 70, n_users),
        'gender': np.random.choice(['M', 'F', 'Other'], n_users),
        'location': np.random.choice(['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'JP'], n_users),
        'subscription_type': np.random.choice(['Basic', 'Standard', 'Premium'], n_users),
        'signup_date': pd.date_range('2018-01-01', '2023-12-31', periods=n_users)
    }
    
    users_df = pd.DataFrame(users_data)
    users_df.to_csv('data/users.csv', index=False)
    
    # Generate sample ratings data
    n_ratings = 50000
    
    ratings_data = {
        'user_id': np.random.randint(1, n_users + 1, n_ratings),
        'movie_id': np.random.randint(1, n_movies + 1, n_ratings),
        'rating': np.random.choice([1, 2, 3, 4, 5], n_ratings, p=[0.05, 0.1, 0.2, 0.35, 0.3]),
        'timestamp': pd.date_range('2020-01-01', '2023-12-31', periods=n_ratings),
        'watch_duration': np.random.normal(0.75, 0.25, n_ratings).clip(0, 1)  # Fraction of movie watched
    }
    
    ratings_df = pd.DataFrame(ratings_data)
    # Remove duplicate user-movie pairs
    ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'movie_id'])
    ratings_df.to_csv('data/ratings.csv', index=False)
    
    print(f"✅ Generated sample data:")
    print(f"   - {len(movies_df)} movies")
    print(f"   - {len(users_df)} users") 
    print(f"   - {len(ratings_df)} ratings")
    print(f"   - Data sparsity: {1 - len(ratings_df)/(len(movies_df) * len(users_df)):.1%}")

if __name__ == "__main__":
    generate_sample_data()
