"""
Data loading and preprocessing utilities for Netflix Recommendation Engine
"""
import pandas as pd
import numpy as np
import requests
import zipfile
import os
from io import BytesIO
from typing import Tuple, Dict, List
import streamlit as st

class DataLoader:
    """Handle data loading and preprocessing for the recommendation system"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
    
    @st.cache_data
    def load_movielens_data(_self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load MovieLens 100K dataset
        Returns: ratings, movies, users DataFrames
        """
        base_url = "http://files.grouplens.org/datasets/movielens/ml-100k/"
        
        # Load ratings data
        ratings_columns = ['user_id', 'item_id', 'rating', 'timestamp']
        ratings = pd.read_csv(
            base_url + "u.data", 
            sep='\t', 
            names=ratings_columns,
            encoding='latin-1'
        )
        
        # Load movie data
        movies_columns = ['item_id', 'title', 'release_date', 'video_release_date', 
                         'imdb_url'] + [f'genre_{i}' for i in range(19)]
        movies = pd.read_csv(
            base_url + "u.item", 
            sep='|', 
            names=movies_columns,
            encoding='latin-1'
        )
        
        # Load user data
        users_columns = ['user_id', 'age', 'gender', 'occupation', 'zip_code']
        users = pd.read_csv(
            base_url + "u.user", 
            sep='|', 
            names=users_columns,
            encoding='latin-1'
        )
        
        return ratings, movies, users
    
    def create_synthetic_netflix_data(self, n_users: int = 1000, n_movies: int = 500) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create synthetic Netflix-like data for demonstration
        """
        # Generate synthetic movie data
        genres = ['Action', 'Comedy', 'Drama', 'Horror', 'Romance', 'Sci-Fi', 'Thriller']
        np.random.seed(42)
        
        movies_data = {
            'movie_id': range(1, n_movies + 1),
            'title': [f"Movie_{i}" for i in range(1, n_movies + 1)],
            'genre': np.random.choice(genres, n_movies),
            'release_year': np.random.randint(1990, 2024, n_movies),
            'duration': np.random.normal(105, 20, n_movies).astype(int)
        }
        movies_df = pd.DataFrame(movies_data)
        
        # Generate synthetic user data
        users_data = {
            'user_id': range(1, n_users + 1),
            'age': np.random.randint(18, 70, n_users),
            'gender': np.random.choice(['M', 'F'], n_users),
            'subscription_type': np.random.choice(['Basic', 'Standard', 'Premium'], n_users)
        }
        users_df = pd.DataFrame(users_data)
        
        # Generate synthetic ratings data
        n_ratings = n_users * 20  # Average 20 ratings per user
        ratings_data = {
            'user_id': np.random.randint(1, n_users + 1, n_ratings),
            'movie_id': np.random.randint(1, n_movies + 1, n_ratings),
            'rating': np.random.choice([1, 2, 3, 4, 5], n_ratings, p=[0.1, 0.1, 0.2, 0.3, 0.3]),
            'timestamp': pd.date_range('2020-01-01', '2023-12-31', periods=n_ratings)
        }
        ratings_df = pd.DataFrame(ratings_data)
        
        # Remove duplicate user-movie pairs
        ratings_df = ratings_df.drop_duplicates(subset=['user_id', 'movie_id'])
        
        return ratings_df, movies_df, users_df
    
    def preprocess_data(self, ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame) -> Dict:
        """
        Preprocess the data for machine learning models
        """
        # Create user-item matrix
        user_item_matrix = ratings.pivot_table(
            index='user_id', 
            columns='item_id' if 'item_id' in ratings.columns else 'movie_id',
            values='rating',
            fill_value=0
        )
        
        # Calculate basic statistics
        stats = {
            'n_users': ratings['user_id'].nunique(),
            'n_items': ratings['item_id' if 'item_id' in ratings.columns else 'movie_id'].nunique(),
            'n_ratings': len(ratings),
            'sparsity': 1 - len(ratings) / (ratings['user_id'].nunique() * 
                                           ratings['item_id' if 'item_id' in ratings.columns else 'movie_id'].nunique()),
            'avg_rating': ratings['rating'].mean(),
            'rating_std': ratings['rating'].std()
        }
        
        # Create item features for content-based filtering
        if 'genre' in movies.columns:
            # For synthetic data
            item_features = pd.get_dummies(movies['genre'])
        else:
            # For MovieLens data
            genre_cols = [col for col in movies.columns if col.startswith('genre_')]
            item_features = movies[genre_cols]
        
        return {
            'user_item_matrix': user_item_matrix,
            'item_features': item_features,
            'stats': stats,
            'ratings_clean': ratings,
            'movies_clean': movies,
            'users_clean': users
        }
    
    def get_data_insights(self, ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame) -> Dict:
        """
        Generate insights for data exploration
        """
        insights = {}
        
        # Rating distribution
        insights['rating_dist'] = ratings['rating'].value_counts().sort_index()
        
        # Most rated movies
        movie_ratings = ratings.groupby('item_id' if 'item_id' in ratings.columns else 'movie_id').agg({
            'rating': ['count', 'mean']
        }).round(2)
        movie_ratings.columns = ['rating_count', 'avg_rating']
        movie_ratings = movie_ratings.reset_index()
        
        # Merge with movie titles
        item_col = 'item_id' if 'item_id' in ratings.columns else 'movie_id'
        insights['popular_movies'] = movie_ratings.merge(
            movies[[item_col, 'title']], 
            on=item_col
        ).sort_values('rating_count', ascending=False).head(10)
        
        # User activity
        user_activity = ratings.groupby('user_id')['rating'].count()
        insights['user_activity'] = {
            'mean_ratings_per_user': user_activity.mean(),
            'median_ratings_per_user': user_activity.median(),
            'most_active_users': user_activity.nlargest(5)
        }
        
        # Genre analysis (if available)
        if 'genre' in movies.columns:
            genre_ratings = ratings.merge(movies[['movie_id', 'genre']], on='movie_id')
            insights['genre_popularity'] = genre_ratings.groupby('genre')['rating'].agg(['count', 'mean']).round(2)
        
        return insights
