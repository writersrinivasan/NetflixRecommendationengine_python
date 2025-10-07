"""
Machine Learning models for the Netflix Recommendation Engine
"""
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error
from scipy.sparse import csr_matrix
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
from typing import Tuple, List, Dict, Any
import streamlit as st

class CollaborativeFilteringModel:
    """
    Collaborative Filtering using Matrix Factorization and User-Based approaches
    """
    
    def __init__(self, method: str = "svd", n_factors: int = 50):
        self.method = method
        self.n_factors = n_factors
        self.model = None
        self.user_item_matrix = None
        self.trained = False
        
    def fit(self, user_item_matrix: pd.DataFrame):
        """Train the collaborative filtering model"""
        self.user_item_matrix = user_item_matrix
        
        if self.method == "svd":
            # Matrix Factorization using SVD
            self.model = TruncatedSVD(n_components=self.n_factors, random_state=42)
            self.user_factors = self.model.fit_transform(user_item_matrix)
            self.item_factors = self.model.components_
            
        elif self.method == "user_based":
            # User-based collaborative filtering
            user_similarity = cosine_similarity(user_item_matrix)
            self.user_similarity_df = pd.DataFrame(
                user_similarity,
                index=user_item_matrix.index,
                columns=user_item_matrix.index
            )
            
        elif self.method == "item_based":
            # Item-based collaborative filtering
            item_similarity = cosine_similarity(user_item_matrix.T)
            self.item_similarity_df = pd.DataFrame(
                item_similarity,
                index=user_item_matrix.columns,
                columns=user_item_matrix.columns
            )
        
        self.trained = True
        
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for a user-item pair"""
        if not self.trained:
            raise ValueError("Model must be trained before making predictions")
            
        if self.method == "svd":
            user_idx = self.user_item_matrix.index.get_loc(user_id)
            item_idx = self.user_item_matrix.columns.get_loc(item_id)
            
            prediction = np.dot(self.user_factors[user_idx], self.item_factors[:, item_idx])
            return np.clip(prediction, 1, 5)
            
        elif self.method == "user_based":
            return self._user_based_predict(user_id, item_id)
            
        elif self.method == "item_based":
            return self._item_based_predict(user_id, item_id)
    
    def _user_based_predict(self, user_id: int, item_id: int) -> float:
        """User-based collaborative filtering prediction"""
        if user_id not in self.user_item_matrix.index or item_id not in self.user_item_matrix.columns:
            return self.user_item_matrix.mean().mean()
        
        # Find users who rated this item
        item_ratings = self.user_item_matrix[item_id]
        rated_users = item_ratings[item_ratings > 0].index
        
        if len(rated_users) == 0:
            return self.user_item_matrix.mean().mean()
        
        # Calculate weighted average based on user similarity
        similarities = self.user_similarity_df.loc[user_id, rated_users]
        ratings = item_ratings[rated_users]
        
        if similarities.sum() == 0:
            return ratings.mean()
        
        weighted_sum = (similarities * ratings).sum()
        similarity_sum = similarities.abs().sum()
        
        return weighted_sum / similarity_sum if similarity_sum > 0 else ratings.mean()
    
    def _item_based_predict(self, user_id: int, item_id: int) -> float:
        """Item-based collaborative filtering prediction"""
        if user_id not in self.user_item_matrix.index or item_id not in self.user_item_matrix.columns:
            return self.user_item_matrix.mean().mean()
        
        # Find items rated by this user
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings[user_ratings > 0].index
        
        if len(rated_items) == 0:
            return self.user_item_matrix.mean().mean()
        
        # Calculate weighted average based on item similarity
        similarities = self.item_similarity_df.loc[item_id, rated_items]
        ratings = user_ratings[rated_items]
        
        if similarities.sum() == 0:
            return ratings.mean()
        
        weighted_sum = (similarities * ratings).sum()
        similarity_sum = similarities.abs().sum()
        
        return weighted_sum / similarity_sum if similarity_sum > 0 else ratings.mean()
    
    def recommend(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user"""
        if not self.trained:
            raise ValueError("Model must be trained before making recommendations")
        
        if user_id not in self.user_item_matrix.index:
            # Cold start: return popular items
            item_popularity = self.user_item_matrix.sum(axis=0).sort_values(ascending=False)
            return [(item_id, score) for item_id, score in item_popularity.head(n_recommendations).items()]
        
        # Get items not yet rated by the user
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_items = user_ratings[user_ratings == 0].index
        
        # Predict ratings for unrated items
        predictions = []
        for item_id in unrated_items:
            try:
                pred_rating = self.predict(user_id, item_id)
                predictions.append((item_id, pred_rating))
            except:
                continue
        
        # Sort by predicted rating and return top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


class ContentBasedModel:
    """
    Content-based filtering using item features
    """
    
    def __init__(self):
        self.item_features = None
        self.item_similarity = None
        self.trained = False
    
    def fit(self, item_features: pd.DataFrame, user_item_matrix: pd.DataFrame):
        """Train the content-based model"""
        self.item_features = item_features
        self.user_item_matrix = user_item_matrix
        
        # Calculate item similarity based on features
        self.item_similarity = cosine_similarity(item_features)
        self.item_similarity_df = pd.DataFrame(
            self.item_similarity,
            index=item_features.index,
            columns=item_features.index
        )
        
        self.trained = True
    
    def recommend(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Generate recommendations based on user's rating history and item similarity"""
        if not self.trained:
            raise ValueError("Model must be trained before making recommendations")
        
        if user_id not in self.user_item_matrix.index:
            # Cold start: return random items
            return [(item_id, 3.0) for item_id in self.item_features.index[:n_recommendations]]
        
        user_ratings = self.user_item_matrix.loc[user_id]
        rated_items = user_ratings[user_ratings > 0]
        
        if len(rated_items) == 0:
            return [(item_id, 3.0) for item_id in self.item_features.index[:n_recommendations]]
        
        # Calculate content-based scores
        content_scores = {}
        
        for item_id in self.item_features.index:
            if item_id in rated_items.index:
                continue  # Skip already rated items
            
            # Calculate weighted similarity score
            weighted_score = 0
            total_weight = 0
            
            for rated_item_id, rating in rated_items.items():
                if rated_item_id in self.item_similarity_df.index:
                    similarity = self.item_similarity_df.loc[item_id, rated_item_id]
                    weighted_score += similarity * rating
                    total_weight += similarity
            
            if total_weight > 0:
                content_scores[item_id] = weighted_score / total_weight
            else:
                content_scores[item_id] = 3.0  # Default rating
        
        # Sort by score and return top N
        sorted_scores = sorted(content_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_scores[:n_recommendations]


class NeuralCollaborativeFiltering:
    """
    Deep Learning approach using Neural Collaborative Filtering
    """
    
    def __init__(self, embedding_size: int = 50, hidden_units: List[int] = [128, 64]):
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required for Neural Collaborative Filtering. Install with: pip install tensorflow")
        
        self.embedding_size = embedding_size
        self.hidden_units = hidden_units
        self.model = None
        self.user_encoder = None
        self.item_encoder = None
        self.trained = False
    
    def build_model(self, n_users: int, n_items: int):
        """Build the neural collaborative filtering model"""
        # User and item inputs
        user_input = tf.keras.Input(shape=(), name='user_id')
        item_input = tf.keras.Input(shape=(), name='item_id')
        
        # Embedding layers
        user_embedding = tf.keras.layers.Embedding(
            n_users, self.embedding_size, name='user_embedding'
        )(user_input)
        item_embedding = tf.keras.layers.Embedding(
            n_items, self.embedding_size, name='item_embedding'
        )(item_input)
        
        # Flatten embeddings
        user_vec = tf.keras.layers.Flatten()(user_embedding)
        item_vec = tf.keras.layers.Flatten()(item_embedding)
        
        # Concatenate user and item vectors
        concat = tf.keras.layers.Concatenate()([user_vec, item_vec])
        
        # Hidden layers
        x = concat
        for units in self.hidden_units:
            x = tf.keras.layers.Dense(units, activation='relu')(x)
            x = tf.keras.layers.Dropout(0.2)(x)
        
        # Output layer
        output = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        output = tf.keras.layers.Lambda(lambda x: x * 4 + 1)(output)  # Scale to 1-5 rating range
        
        self.model = tf.keras.Model(inputs=[user_input, item_input], outputs=output)
        self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return self.model
    
    def fit(self, ratings: pd.DataFrame, epochs: int = 10, batch_size: int = 512):
        """Train the neural collaborative filtering model"""
        # Prepare data
        user_col = 'user_id'
        item_col = 'item_id' if 'item_id' in ratings.columns else 'movie_id'
        
        # Create user and item encoders
        unique_users = ratings[user_col].unique()
        unique_items = ratings[item_col].unique()
        
        self.user_encoder = {user: idx for idx, user in enumerate(unique_users)}
        self.item_encoder = {item: idx for idx, item in enumerate(unique_items)}
        
        # Encode users and items
        user_encoded = ratings[user_col].map(self.user_encoder)
        item_encoded = ratings[item_col].map(self.item_encoder)
        
        # Build model
        n_users = len(unique_users)
        n_items = len(unique_items)
        self.build_model(n_users, n_items)
        
        # Train model
        history = self.model.fit(
            [user_encoded, item_encoded], 
            ratings['rating'],
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=0
        )
        
        self.trained = True
        return history
    
    def predict(self, user_id: int, item_id: int) -> float:
        """Predict rating for a user-item pair"""
        if not self.trained:
            raise ValueError("Model must be trained before making predictions")
        
        if user_id not in self.user_encoder or item_id not in self.item_encoder:
            return 3.0  # Default rating for cold start
        
        user_encoded = self.user_encoder[user_id]
        item_encoded = self.item_encoder[item_id]
        
        prediction = self.model.predict([[user_encoded], [item_encoded]], verbose=0)[0][0]
        return np.clip(prediction, 1, 5)
    
    def recommend(self, user_id: int, item_candidates: List[int], n_recommendations: int = 10) -> List[Tuple[int, float]]:
        """Generate recommendations for a user"""
        if not self.trained:
            raise ValueError("Model must be trained before making recommendations")
        
        if user_id not in self.user_encoder:
            return [(item_id, 3.0) for item_id in item_candidates[:n_recommendations]]
        
        predictions = []
        for item_id in item_candidates:
            if item_id in self.item_encoder:
                pred_rating = self.predict(user_id, item_id)
                predictions.append((item_id, pred_rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


class ModelEvaluator:
    """
    Evaluate recommendation models
    """
    
    @staticmethod
    def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Square Error"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    @staticmethod
    def calculate_precision_at_k(recommended_items: List[int], relevant_items: List[int], k: int) -> float:
        """Calculate Precision@K"""
        if k == 0:
            return 0.0
        
        recommended_k = recommended_items[:k]
        relevant_recommended = len(set(recommended_k) & set(relevant_items))
        return relevant_recommended / k
    
    @staticmethod
    def calculate_recall_at_k(recommended_items: List[int], relevant_items: List[int], k: int) -> float:
        """Calculate Recall@K"""
        if len(relevant_items) == 0:
            return 0.0
        
        recommended_k = recommended_items[:k]
        relevant_recommended = len(set(recommended_k) & set(relevant_items))
        return relevant_recommended / len(relevant_items)
    
    @staticmethod
    def evaluate_model(model, test_ratings: pd.DataFrame, k: int = 10) -> Dict[str, float]:
        """Evaluate a recommendation model"""
        user_col = 'user_id'
        item_col = 'item_id' if 'item_id' in test_ratings.columns else 'movie_id'
        
        precision_scores = []
        recall_scores = []
        rmse_scores = []
        
        # Group by user
        for user_id, user_ratings in test_ratings.groupby(user_col):
            # Get actual high-rated items (rating >= 4)
            relevant_items = user_ratings[user_ratings['rating'] >= 4][item_col].tolist()
            
            if len(relevant_items) == 0:
                continue
            
            try:
                # Get recommendations
                if hasattr(model, 'recommend'):
                    recommendations = model.recommend(user_id, k)
                    recommended_items = [item_id for item_id, _ in recommendations]
                else:
                    continue
                
                # Calculate metrics
                precision = ModelEvaluator.calculate_precision_at_k(recommended_items, relevant_items, k)
                recall = ModelEvaluator.calculate_recall_at_k(recommended_items, relevant_items, k)
                
                precision_scores.append(precision)
                recall_scores.append(recall)
                
            except Exception as e:
                continue
        
        return {
            'precision_at_k': np.mean(precision_scores) if precision_scores else 0.0,
            'recall_at_k': np.mean(recall_scores) if recall_scores else 0.0,
            'coverage': len(precision_scores) / len(test_ratings[user_col].unique())
        }
