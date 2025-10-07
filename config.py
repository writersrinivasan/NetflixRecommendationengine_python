"""
Configuration and constants for the Netflix Recommendation Engine
"""

# Data Configuration
DATA_CONFIG = {
    'movielens_url': 'http://files.grouplens.org/datasets/movielens/ml-100k/',
    'cache_dir': 'data/cache',
    'processed_data_dir': 'data/processed'
}

# Model Configuration
MODEL_CONFIG = {
    'collaborative_filtering': {
        'n_factors': 50,
        'methods': ['svd', 'user_based', 'item_based']
    },
    'content_based': {
        'similarity_metric': 'cosine',
        'n_neighbors': 20
    },
    'neural_cf': {
        'embedding_size': 50,
        'hidden_units': [128, 64, 32],
        'dropout_rate': 0.2,
        'learning_rate': 0.001
    }
}

# Evaluation Configuration
EVAL_CONFIG = {
    'test_size': 0.2,
    'k_values': [5, 10, 20],
    'metrics': ['precision', 'recall', 'coverage', 'diversity']
}

# A/B Testing Configuration
AB_TEST_CONFIG = {
    'min_sample_size': 100,
    'significance_level': 0.05,
    'power': 0.8,
    'min_effect_size': 0.01
}

# Streamlit Configuration
UI_CONFIG = {
    'page_title': 'Netflix Recommendation Engine',
    'page_icon': '🎬',
    'layout': 'wide',
    'theme': {
        'primary_color': '#E50914',
        'background_color': '#141414',
        'secondary_background_color': '#1f1f1f'
    }
}

# Netflix Colors and Styling
NETFLIX_COLORS = {
    'red': '#E50914',
    'black': '#141414',
    'dark_gray': '#1f1f1f',
    'light_gray': '#564d4d',
    'white': '#ffffff'
}
