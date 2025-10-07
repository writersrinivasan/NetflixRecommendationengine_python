"""
Visualization utilities for the Netflix Recommendation Engine
"""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from typing import Dict, List, Tuple, Any

class RecommendationVisualizer:
    """Create interactive visualizations for the recommendation system"""
    
    @staticmethod
    def plot_rating_distribution(ratings: pd.DataFrame) -> go.Figure:
        """Plot distribution of ratings"""
        rating_counts = ratings['rating'].value_counts().sort_index()
        
        fig = px.bar(
            x=rating_counts.index,
            y=rating_counts.values,
            title="Distribution of Movie Ratings",
            labels={'x': 'Rating', 'y': 'Count'},
            color=rating_counts.values,
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            showlegend=False,
            xaxis_title="Rating",
            yaxis_title="Number of Ratings",
            font=dict(size=12)
        )
        
        return fig
    
    @staticmethod
    def plot_popular_movies(popular_movies: pd.DataFrame) -> go.Figure:
        """Plot most popular movies by rating count"""
        fig = px.bar(
            popular_movies.head(10),
            x='rating_count',
            y='title',
            orientation='h',
            title="Top 10 Most Rated Movies",
            labels={'rating_count': 'Number of Ratings', 'title': 'Movie Title'},
            color='avg_rating',
            color_continuous_scale='RdYlBu_r'
        )
        
        fig.update_layout(
            height=500,
            yaxis={'categoryorder': 'total ascending'},
            coloraxis_colorbar=dict(title="Average Rating")
        )
        
        return fig
    
    @staticmethod
    def plot_user_activity(user_activity: Dict) -> go.Figure:
        """Plot user activity distribution"""
        # Create histogram of ratings per user
        fig = go.Figure()
        
        # Add histogram
        fig.add_trace(go.Histogram(
            x=user_activity['most_active_users'].values,
            nbinsx=30,
            name="Ratings per User",
            marker_color='skyblue',
            opacity=0.7
        ))
        
        # Add mean line
        mean_val = user_activity['mean_ratings_per_user']
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_val:.1f}"
        )
        
        fig.update_layout(
            title="Distribution of User Activity (Ratings per User)",
            xaxis_title="Number of Ratings",
            yaxis_title="Number of Users",
            showlegend=False
        )
        
        return fig
    
    @staticmethod
    def plot_genre_analysis(genre_data: pd.DataFrame) -> go.Figure:
        """Plot genre popularity and ratings"""
        if genre_data.empty:
            return go.Figure().add_annotation(text="No genre data available")
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Genre Popularity', 'Average Rating by Genre'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Genre popularity (count)
        fig.add_trace(
            go.Bar(
                x=genre_data.index,
                y=genre_data['count'],
                name='Count',
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        # Average rating by genre
        fig.add_trace(
            go.Bar(
                x=genre_data.index,
                y=genre_data['mean'],
                name='Avg Rating',
                marker_color='orange'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="Genre Analysis",
            showlegend=False,
            height=400
        )
        
        return fig
    
    @staticmethod
    def plot_recommendation_comparison(recommendations_a: List[Tuple], recommendations_b: List[Tuple], 
                                     movies_df: pd.DataFrame, model_a_name: str = "Model A", 
                                     model_b_name: str = "Model B") -> go.Figure:
        """Compare recommendations from two different models"""
        
        # Prepare data for comparison
        items_a = [item[0] for item in recommendations_a[:10]]
        scores_a = [item[1] for item in recommendations_a[:10]]
        
        items_b = [item[0] for item in recommendations_b[:10]]
        scores_b = [item[1] for item in recommendations_b[:10]]
        
        # Get movie titles
        item_col = 'item_id' if 'item_id' in movies_df.columns else 'movie_id'
        titles_a = []
        titles_b = []
        
        for item_id in items_a:
            title = movies_df[movies_df[item_col] == item_id]['title'].iloc[0] if len(movies_df[movies_df[item_col] == item_id]) > 0 else f"Movie {item_id}"
            titles_a.append(title[:30] + "..." if len(title) > 30 else title)
        
        for item_id in items_b:
            title = movies_df[movies_df[item_col] == item_id]['title'].iloc[0] if len(movies_df[movies_df[item_col] == item_id]) > 0 else f"Movie {item_id}"
            titles_b.append(title[:30] + "..." if len(title) > 30 else title)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(f'{model_a_name} Recommendations', f'{model_b_name} Recommendations'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Model A recommendations
        fig.add_trace(
            go.Bar(
                y=titles_a,
                x=scores_a,
                orientation='h',
                name=model_a_name,
                marker_color='lightblue'
            ),
            row=1, col=1
        )
        
        # Model B recommendations
        fig.add_trace(
            go.Bar(
                y=titles_b,
                x=scores_b,
                orientation='h',
                name=model_b_name,
                marker_color='lightcoral'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text="A/B Testing: Model Comparison",
            showlegend=False,
            height=600
        )
        
        return fig
    
    @staticmethod
    def plot_model_metrics(metrics_a: Dict, metrics_b: Dict, model_a_name: str = "Model A", 
                          model_b_name: str = "Model B") -> go.Figure:
        """Plot comparison of model evaluation metrics"""
        
        metrics = ['precision_at_k', 'recall_at_k', 'coverage']
        values_a = [metrics_a.get(metric, 0) for metric in metrics]
        values_b = [metrics_b.get(metric, 0) for metric in metrics]
        
        fig = go.Figure(data=[
            go.Bar(name=model_a_name, x=metrics, y=values_a, marker_color='lightblue'),
            go.Bar(name=model_b_name, x=metrics, y=values_b, marker_color='lightcoral')
        ])
        
        fig.update_layout(
            title='Model Performance Comparison',
            xaxis_title='Metrics',
            yaxis_title='Score',
            barmode='group',
            height=400
        )
        
        return fig
    
    @staticmethod
    def plot_learning_curve(history: Any) -> go.Figure:
        """Plot training history for neural models"""
        if history is None:
            return go.Figure().add_annotation(text="No training history available")
        
        epochs = range(1, len(history.history['loss']) + 1)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Training Loss', 'Training MAE'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Loss plot
        fig.add_trace(
            go.Scatter(
                x=list(epochs),
                y=history.history['loss'],
                mode='lines',
                name='Training Loss',
                line=dict(color='blue')
            ),
            row=1, col=1
        )
        
        if 'val_loss' in history.history:
            fig.add_trace(
                go.Scatter(
                    x=list(epochs),
                    y=history.history['val_loss'],
                    mode='lines',
                    name='Validation Loss',
                    line=dict(color='red')
                ),
                row=1, col=1
            )
        
        # MAE plot
        if 'mae' in history.history:
            fig.add_trace(
                go.Scatter(
                    x=list(epochs),
                    y=history.history['mae'],
                    mode='lines',
                    name='Training MAE',
                    line=dict(color='green')
                ),
                row=1, col=2
            )
        
        if 'val_mae' in history.history:
            fig.add_trace(
                go.Scatter(
                    x=list(epochs),
                    y=history.history['val_mae'],
                    mode='lines',
                    name='Validation MAE',
                    line=dict(color='orange')
                ),
                row=1, col=2
            )
        
        fig.update_layout(
            title_text="Neural Model Training Progress",
            height=400
        )
        
        return fig
    
    @staticmethod
    def plot_user_preference_evolution(user_ratings_history: List[Dict]) -> go.Figure:
        """Plot how user preferences evolve over time"""
        if not user_ratings_history:
            return go.Figure().add_annotation(text="No user interaction history available")
        
        # Extract data for plotting
        timestamps = [entry['timestamp'] for entry in user_ratings_history]
        ratings = [entry['rating'] for entry in user_ratings_history]
        movies = [entry['movie_title'][:20] + "..." if len(entry['movie_title']) > 20 
                 else entry['movie_title'] for entry in user_ratings_history]
        
        fig = go.Figure()
        
        # Add scatter plot for ratings over time
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=ratings,
            mode='markers+lines',
            text=movies,
            hovertemplate='<b>%{text}</b><br>Rating: %{y}<br>Time: %{x}<extra></extra>',
            marker=dict(
                size=10,
                color=ratings,
                colorscale='RdYlBu_r',
                showscale=True,
                colorbar=dict(title="Rating")
            )
        ))
        
        fig.update_layout(
            title="User Rating History Over Time",
            xaxis_title="Time",
            yaxis_title="Rating",
            height=400
        )
        
        return fig
    
    @staticmethod
    def plot_diversity_metrics(recommendations: List[Tuple], movies_df: pd.DataFrame) -> go.Figure:
        """Plot diversity metrics of recommendations"""
        if not recommendations:
            return go.Figure().add_annotation(text="No recommendations available")
        
        item_col = 'item_id' if 'item_id' in movies_df.columns else 'movie_id'
        
        # Get genres for recommended items
        recommended_items = [item[0] for item in recommendations]
        
        if 'genre' in movies_df.columns:
            # For synthetic data
            recommended_movies = movies_df[movies_df[item_col].isin(recommended_items)]
            genre_counts = recommended_movies['genre'].value_counts()
        else:
            # For MovieLens data, check genre columns
            genre_cols = [col for col in movies_df.columns if col.startswith('genre_')]
            if genre_cols:
                recommended_movies = movies_df[movies_df[item_col].isin(recommended_items)]
                genre_counts = recommended_movies[genre_cols].sum()
                genre_counts = genre_counts[genre_counts > 0]
            else:
                return go.Figure().add_annotation(text="No genre information available")
        
        fig = px.pie(
            values=genre_counts.values,
            names=genre_counts.index,
            title="Genre Diversity in Recommendations"
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        
        return fig
    
    @staticmethod
    def create_recommendation_dashboard(user_id: int, recommendations: List[Tuple], 
                                      movies_df: pd.DataFrame, user_ratings: pd.DataFrame) -> go.Figure:
        """Create a comprehensive dashboard for user recommendations"""
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Top Recommendations', 'User Rating History', 
                          'Recommendation Scores', 'Genre Diversity'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "pie"}]]
        )
        
        # Top recommendations
        items = [item[0] for item in recommendations[:10]]
        scores = [item[1] for item in recommendations[:10]]
        item_col = 'item_id' if 'item_id' in movies_df.columns else 'movie_id'
        
        titles = []
        for item_id in items:
            movie_data = movies_df[movies_df[item_col] == item_id]
            if len(movie_data) > 0:
                title = movie_data['title'].iloc[0]
                titles.append(title[:20] + "..." if len(title) > 20 else title)
            else:
                titles.append(f"Movie {item_id}")
        
        fig.add_trace(
            go.Bar(y=titles, x=scores, orientation='h', marker_color='lightblue'),
            row=1, col=1
        )
        
        # User rating history
        user_data = user_ratings[user_ratings['user_id'] == user_id]
        if len(user_data) > 0:
            fig.add_trace(
                go.Scatter(
                    x=range(len(user_data)),
                    y=user_data['rating'],
                    mode='markers+lines',
                    marker_color='orange'
                ),
                row=1, col=2
            )
        
        # Recommendation scores distribution
        fig.add_trace(
            go.Bar(x=range(1, 11), y=scores, marker_color='lightgreen'),
            row=2, col=1
        )
        
        # Genre diversity (simplified)
        if 'genre' in movies_df.columns:
            recommended_movies = movies_df[movies_df[item_col].isin(items)]
            if len(recommended_movies) > 0:
                genre_counts = recommended_movies['genre'].value_counts()
                fig.add_trace(
                    go.Pie(labels=genre_counts.index, values=genre_counts.values),
                    row=2, col=2
                )
        
        fig.update_layout(
            title_text=f"Recommendation Dashboard for User {user_id}",
            showlegend=False,
            height=800
        )
        
        return fig
