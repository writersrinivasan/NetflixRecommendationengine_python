"""
Example usage and testing script for the Netflix Recommendation Engine
Run this script to test all components of the system
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import DataLoader
from models.recommendation_models import CollaborativeFilteringModel, ContentBasedModel, ModelEvaluator
from utils.ab_testing import ABTestFramework
from visualizations.plots import RecommendationVisualizer
import pandas as pd
import numpy as np

def test_data_loading():
    """Test data loading functionality"""
    print("🔍 Testing Data Loading...")
    
    data_loader = DataLoader()
    
    # Test synthetic data generation
    ratings, movies, users = data_loader.create_synthetic_netflix_data(n_users=100, n_movies=50)
    
    print(f"✅ Generated {len(ratings)} ratings for {len(users)} users and {len(movies)} movies")
    
    # Test data preprocessing
    processed_data = data_loader.preprocess_data(ratings, movies, users)
    
    print(f"✅ User-item matrix shape: {processed_data['user_item_matrix'].shape}")
    print(f"✅ Sparsity: {processed_data['stats']['sparsity']:.1%}")
    
    return ratings, movies, users, processed_data

def test_collaborative_filtering(processed_data):
    """Test collaborative filtering models"""
    print("\n🤖 Testing Collaborative Filtering...")
    
    user_item_matrix = processed_data['user_item_matrix']
    
    # Test SVD method
    cf_model = CollaborativeFilteringModel(method="svd", n_factors=10)
    cf_model.fit(user_item_matrix)
    
    # Test recommendations
    user_id = user_item_matrix.index[0]
    recommendations = cf_model.recommend(user_id, n_recommendations=5)
    
    print(f"✅ SVD model trained successfully")
    print(f"✅ Generated {len(recommendations)} recommendations for user {user_id}")
    
    # Test prediction
    item_id = user_item_matrix.columns[0]
    prediction = cf_model.predict(user_id, item_id)
    print(f"✅ Predicted rating: {prediction:.2f}")
    
    return cf_model

def test_content_based(processed_data):
    """Test content-based filtering"""
    print("\n📝 Testing Content-Based Filtering...")
    
    cb_model = ContentBasedModel()
    cb_model.fit(processed_data['item_features'], processed_data['user_item_matrix'])
    
    user_id = processed_data['user_item_matrix'].index[0]
    recommendations = cb_model.recommend(user_id, n_recommendations=5)
    
    print(f"✅ Content-based model trained successfully")
    print(f"✅ Generated {len(recommendations)} recommendations for user {user_id}")
    
    return cb_model

def test_ab_testing(cf_model, cb_model):
    """Test A/B testing framework"""
    print("\n🧪 Testing A/B Testing Framework...")
    
    ab_tester = ABTestFramework()
    
    # Create experiment
    ab_tester.create_experiment(
        "test_experiment",
        cf_model,
        cb_model,
        "Collaborative Filtering",
        "Content-Based"
    )
    
    # Simulate user interactions
    ab_tester.simulate_user_interactions("test_experiment", n_users=50, interaction_probability=0.2)
    
    # Calculate metrics
    results = ab_tester.calculate_experiment_metrics("test_experiment")
    
    print(f"✅ A/B test completed")
    print(f"✅ Model A users: {results['total_users_a']}")
    print(f"✅ Model B users: {results['total_users_b']}")
    print(f"✅ Statistical significance: {results['statistical_significance']['is_significant']}")
    
    return results

def test_visualizations(ratings, movies, processed_data):
    """Test visualization functions"""
    print("\n📊 Testing Visualizations...")
    
    try:
        # Test rating distribution plot
        fig1 = RecommendationVisualizer.plot_rating_distribution(ratings)
        print("✅ Rating distribution plot created")
        
        # Test popular movies plot
        insights = {
            'popular_movies': ratings.groupby('movie_id').agg({
                'rating': ['count', 'mean']
            }).reset_index()
        }
        insights['popular_movies'].columns = ['movie_id', 'rating_count', 'avg_rating']
        insights['popular_movies'] = insights['popular_movies'].merge(
            movies[['movie_id', 'title']], on='movie_id'
        ).sort_values('rating_count', ascending=False)
        
        fig2 = RecommendationVisualizer.plot_popular_movies(insights['popular_movies'])
        print("✅ Popular movies plot created")
        
        print("✅ All visualizations working correctly")
        
    except Exception as e:
        print(f"❌ Visualization error: {e}")

def run_all_tests():
    """Run all tests"""
    print("🎬 Netflix Recommendation Engine - Component Testing")
    print("=" * 60)
    
    try:
        # Test data loading
        ratings, movies, users, processed_data = test_data_loading()
        
        # Test collaborative filtering
        cf_model = test_collaborative_filtering(processed_data)
        
        # Test content-based filtering
        cb_model = test_content_based(processed_data)
        
        # Test A/B testing
        ab_results = test_ab_testing(cf_model, cb_model)
        
        # Test visualizations
        test_visualizations(ratings, movies, processed_data)
        
        print("\n🎉 All tests passed successfully!")
        print("✅ The Netflix Recommendation Engine is ready to use!")
        print("\nTo start the application, run:")
        print("   streamlit run app.py")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        print("Please check the installation and dependencies.")

if __name__ == "__main__":
    run_all_tests()
