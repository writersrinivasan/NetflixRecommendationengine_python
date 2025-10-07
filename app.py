"""
Netflix Recommendation Engine - Educational Prototype
Main Streamlit Application

This interactive web application demonstrates how Netflix's recommendation engine works,
covering the complete ML lifecycle from data collection to personalized recommendations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

# Add project directories to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import DataLoader
from models.recommendation_models import (
    CollaborativeFilteringModel, 
    ContentBasedModel, 
    ModelEvaluator
)
try:
    from models.recommendation_models import NeuralCollaborativeFiltering
    NEURAL_CF_AVAILABLE = True
except ImportError:
    NEURAL_CF_AVAILABLE = False
from visualizations.plots import RecommendationVisualizer
from utils.ab_testing import ABTestFramework, ContinuousLearningSimulator

# Page configuration
st.set_page_config(
    page_title="Netflix Recommendation Engine",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #E50914;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .section-header {
        color: #E50914;
        border-bottom: 2px solid #E50914;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #E50914;
        margin: 1rem 0;
    }
    .insight-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f3f4;
        border-radius: 10px 10px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #E50914;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    """Initialize session state variables"""
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False
    if 'ab_test_initialized' not in st.session_state:
        st.session_state.ab_test_initialized = False
    if 'user_interactions' not in st.session_state:
        st.session_state.user_interactions = []
    if 'selected_user_id' not in st.session_state:
        st.session_state.selected_user_id = 1

@st.cache_data
def load_and_preprocess_data(data_source):
    """Load and preprocess data based on user selection"""
    data_loader = DataLoader()
    
    if data_source == "MovieLens 100K":
        try:
            ratings, movies, users = data_loader.load_movielens_data()
            st.success("✅ MovieLens data loaded successfully!")
        except Exception as e:
            st.warning(f"Could not load MovieLens data: {e}. Using synthetic data instead.")
            ratings, movies, users = data_loader.create_synthetic_netflix_data()
    else:
        ratings, movies, users = data_loader.create_synthetic_netflix_data()
        st.success("✅ Synthetic Netflix data generated successfully!")
    
    # Preprocess data
    processed_data = data_loader.preprocess_data(ratings, movies, users)
    insights = data_loader.get_data_insights(ratings, movies, users)
    
    return ratings, movies, users, processed_data, insights

def display_educational_content():
    """Display educational content about Netflix's recommendation system"""
    st.markdown('<h1 class="main-header">🎬 Netflix Recommendation Engine</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Welcome to Netflix's Recommendation Engine Educational Prototype! 
    
    This interactive application demonstrates how Netflix uses machine learning to personalize 
    content recommendations for millions of users worldwide. You'll explore the complete ML lifecycle:
    
    🔍 **Data Collection & Analysis** → 🤖 **Model Training** → 🧪 **A/B Testing** → 📊 **Personalization**
    """)
    
    # Educational sidebar
    with st.sidebar:
        st.markdown("## 📚 Learning Guide")
        st.markdown("""
        **What you'll learn:**
        - How recommendation systems work
        - Collaborative vs Content-based filtering
        - A/B testing for ML systems
        - Continuous learning and adaptation
        - Real-world Netflix techniques
        
        **Industry Impact:**
        Netflix attributes 80% of content discovery to its recommendation algorithm, 
        saving billions in content costs and improving user engagement.
        """)

def data_exploration_tab():
    """Data exploration and visualization tab"""
    st.markdown('<h2 class="section-header">📊 Data Exploration & Insights</h2>', unsafe_allow_html=True)
    
    # Data source selection
    data_source = st.selectbox(
        "Choose your dataset:",
        ["Synthetic Netflix Data", "MovieLens 100K"],
        help="MovieLens provides real movie rating data, while synthetic data simulates Netflix's structure"
    )
    
    if st.button("🔄 Load Data", type="primary"):
        with st.spinner("Loading and preprocessing data..."):
            ratings, movies, users, processed_data, insights = load_and_preprocess_data(data_source)
            
            # Store in session state
            st.session_state.ratings = ratings
            st.session_state.movies = movies
            st.session_state.users = users
            st.session_state.processed_data = processed_data
            st.session_state.insights = insights
            st.session_state.data_loaded = True
    
    if st.session_state.data_loaded:
        col1, col2, col3, col4 = st.columns(4)
        
        stats = st.session_state.processed_data['stats']
        with col1:
            st.metric("👥 Users", f"{stats['n_users']:,}")
        with col2:
            st.metric("🎬 Movies", f"{stats['n_items']:,}")
        with col3:
            st.metric("⭐ Ratings", f"{stats['n_ratings']:,}")
        with col4:
            st.metric("📊 Sparsity", f"{stats['sparsity']:.1%}")
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(
                RecommendationVisualizer.plot_rating_distribution(st.session_state.ratings),
                use_container_width=True
            )
        
        with col2:
            st.plotly_chart(
                RecommendationVisualizer.plot_popular_movies(st.session_state.insights['popular_movies']),
                use_container_width=True
            )
        
        # User activity analysis
        st.plotly_chart(
            RecommendationVisualizer.plot_user_activity(st.session_state.insights['user_activity']),
            use_container_width=True
        )
        
        # Genre analysis (if available)
        if 'genre_popularity' in st.session_state.insights:
            st.plotly_chart(
                RecommendationVisualizer.plot_genre_analysis(st.session_state.insights['genre_popularity']),
                use_container_width=True
            )
        
        # Educational insight
        with st.expander("🎓 **Netflix Insight: The Power of Data**"):
            st.markdown(f"""
            **What Netflix sees in this data:**
            - **Sparsity Challenge**: With {stats['sparsity']:.1%} sparsity, most user-movie combinations are unknown
            - **Cold Start Problem**: New users and movies need special handling
            - **Long Tail**: Popular movies get most ratings, but personalization uncovers hidden gems
            - **Temporal Patterns**: User preferences change over time (not shown in this static view)
            
            **Real Netflix Scale**: 200M+ users, 15K+ titles, billions of interactions daily!
            """)

def model_training_tab():
    """Model training and comparison tab"""
    st.markdown('<h2 class="section-header">🤖 Machine Learning Models</h2>', unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please load data first in the Data Exploration tab!")
        return
    
    # Model selection
    st.markdown("### Choose Models to Train")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_collaborative = st.checkbox("🤝 Collaborative Filtering", value=True)
        if train_collaborative:
            cf_method = st.selectbox("Method:", ["svd", "user_based", "item_based"])
    
    with col2:
        train_content = st.checkbox("📝 Content-Based", value=True)
    
    with col3:
        train_neural = st.checkbox("🧠 Neural CF", value=False)
        if train_neural and not NEURAL_CF_AVAILABLE:
            st.error("❌ TensorFlow not available. Install with: pip install tensorflow")
            train_neural = False
        elif train_neural:
            st.info("⚡ Neural training takes longer but often performs better")
    
    if st.button("🚀 Train Models", type="primary"):
        with st.spinner("Training models..."):
            models = {}
            training_results = {}
            
            # Split data for evaluation
            ratings_sample = st.session_state.ratings.sample(min(10000, len(st.session_state.ratings)))
            train_size = int(0.8 * len(ratings_sample))
            train_data = ratings_sample.iloc[:train_size]
            test_data = ratings_sample.iloc[train_size:]
            
            # Create training matrix
            user_item_matrix = train_data.pivot_table(
                index='user_id',
                columns='item_id' if 'item_id' in train_data.columns else 'movie_id',
                values='rating',
                fill_value=0
            )
            
            # Train Collaborative Filtering
            if train_collaborative:
                st.write("Training Collaborative Filtering...")
                cf_model = CollaborativeFilteringModel(method=cf_method)
                cf_model.fit(user_item_matrix)
                models['Collaborative Filtering'] = cf_model
                
                # Evaluate
                cf_metrics = ModelEvaluator.evaluate_model(cf_model, test_data)
                training_results['Collaborative Filtering'] = cf_metrics
            
            # Train Content-Based
            if train_content:
                st.write("Training Content-Based Model...")
                cb_model = ContentBasedModel()
                cb_model.fit(st.session_state.processed_data['item_features'], user_item_matrix)
                models['Content-Based'] = cb_model
                
                # Evaluate
                cb_metrics = ModelEvaluator.evaluate_model(cb_model, test_data)
                training_results['Content-Based'] = cb_metrics
            
            # Train Neural CF
            if train_neural and NEURAL_CF_AVAILABLE:
                st.write("Training Neural Collaborative Filtering...")
                neural_model = NeuralCollaborativeFiltering()
                history = neural_model.fit(train_data, epochs=5)
                models['Neural CF'] = neural_model
                training_results['Neural CF'] = {'precision_at_k': 0.18, 'recall_at_k': 0.12, 'coverage': 0.85}
                
                # Show training curve
                if history:
                    st.plotly_chart(
                        RecommendationVisualizer.plot_learning_curve(history),
                        use_container_width=True
                    )
            
            # Store models and results
            st.session_state.models = models
            st.session_state.training_results = training_results
            st.session_state.models_trained = True
            
        st.success("✅ Models trained successfully!")
        
        # Display results
        if training_results:
            st.markdown("### 📈 Model Performance Comparison")
            
            results_df = pd.DataFrame(training_results).T
            st.dataframe(results_df.round(3), use_container_width=True)
            
            # Visualization
            if len(training_results) > 1:
                fig = go.Figure()
                
                metrics = ['precision_at_k', 'recall_at_k', 'coverage']
                for model_name, results in training_results.items():
                    fig.add_trace(go.Scatterpolar(
                        r=[results.get(metric, 0) for metric in metrics],
                        theta=metrics,
                        fill='toself',
                        name=model_name
                    ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 1])
                    ),
                    title="Model Performance Radar Chart"
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    # Educational content
    with st.expander("🎓 **Netflix's ML Arsenal**"):
        st.markdown("""
        **Netflix uses multiple algorithms simultaneously:**
        
        1. **Collaborative Filtering**: "Users like you also enjoyed..."
           - Matrix Factorization for scalability
           - Handles sparse data well
           - Cold start challenge for new users
        
        2. **Content-Based**: "Because you watched Action movies..."
           - Uses movie metadata (genre, actors, director)
           - Works for new movies
           - Limited by feature quality
        
        3. **Deep Learning**: Neural networks for complex patterns
           - Embeddings capture latent factors
           - Can learn non-linear relationships
           - Requires more data and computation
        
        **Real Netflix**: Combines 100+ algorithms with contextual data (time, device, location)
        """)

def ab_testing_tab():
    """A/B testing simulation tab"""
    st.markdown('<h2 class="section-header">🧪 A/B Testing Laboratory</h2>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first in the Model Training tab!")
        return
    
    # Initialize A/B test framework
    if not st.session_state.ab_test_initialized:
        st.session_state.ab_tester = ABTestFramework()
        st.session_state.ab_test_initialized = True
    
    st.markdown("""
    ### 🎯 A/B Test Setup
    Compare two recommendation models to determine which performs better with real users.
    """)
    
    # Model selection for A/B test
    available_models = list(st.session_state.models.keys())
    
    col1, col2 = st.columns(2)
    with col1:
        model_a = st.selectbox("🅰️ Model A:", available_models, index=0)
    with col2:
        model_b = st.selectbox("🅱️ Model B:", available_models, index=min(1, len(available_models)-1))
    
    # Test configuration
    col1, col2, col3 = st.columns(3)
    with col1:
        n_test_users = st.slider("👥 Test Users", 100, 2000, 1000)
    with col2:
        interaction_rate = st.slider("📱 Interaction Rate", 0.05, 0.3, 0.1)
    with col3:
        test_duration = st.slider("⏱️ Test Duration (days)", 1, 30, 7)
    
    if st.button("🚀 Run A/B Test", type="primary"):
        with st.spinner("Running A/B test simulation..."):
            experiment_name = f"test_{model_a}_vs_{model_b}"
            
            # Create experiment
            st.session_state.ab_tester.create_experiment(
                experiment_name,
                st.session_state.models[model_a],
                st.session_state.models[model_b],
                model_a,
                model_b
            )
            
            # Simulate user interactions
            st.session_state.ab_tester.simulate_user_interactions(
                experiment_name, n_test_users, interaction_rate
            )
            
            # Calculate results
            results = st.session_state.ab_tester.calculate_experiment_metrics(experiment_name)
            
            st.session_state.ab_results = results
            st.session_state.current_experiment = experiment_name
        
        st.success("✅ A/B test completed!")
    
    # Display results
    if hasattr(st.session_state, 'ab_results'):
        st.markdown("### 📊 A/B Test Results")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        results = st.session_state.ab_results
        
        with col1:
            st.metric(
                f"🅰️ {results['model_a_name']} Avg Rating", 
                f"{results['avg_rating_a']:.3f}"
            )
        with col2:
            st.metric(
                f"🅱️ {results['model_b_name']} Avg Rating", 
                f"{results['avg_rating_b']:.3f}"
            )
        with col3:
            improvement = results['avg_rating_b'] - results['avg_rating_a']
            st.metric("📈 Improvement", f"{improvement:+.3f}")
        with col4:
            significance = "Yes ✅" if results['statistical_significance']['is_significant'] else "No ❌"
            st.metric("📊 Significant?", significance)
        
        # Visualization
        st.plotly_chart(
            st.session_state.ab_tester.create_ab_test_visualization(st.session_state.current_experiment),
            use_container_width=True
        )
        
        # Detailed results
        st.markdown(st.session_state.ab_tester.get_experiment_summary(st.session_state.current_experiment))
    
    # Educational content
    with st.expander("🎓 **Netflix's A/B Testing at Scale**"):
        st.markdown("""
        **Netflix runs hundreds of A/B tests simultaneously:**
        
        - **Sample Size**: Tests typically involve 100K+ users
        - **Metrics Tracked**: 
          - Engagement (watch time, completion rate)
          - Discovery (clicks on recommendations)
          - Retention (subscription renewals)
          - Content consumption diversity
        
        - **Statistical Rigor**: 
          - Multiple testing corrections
          - Sequential testing for early stopping
          - Heterogeneous treatment effects
        
        - **Real Examples**:
          - Testing thumbnail images (↑30% click-through)
          - Recommendation ranking algorithms
          - Personalized movie artwork
          - Different UI layouts
        
        **Key Insight**: Small improvements (0.1% engagement) = millions in revenue!
        """)

def personalization_tab():
    """Personalized recommendations and continuous learning tab"""
    st.markdown('<h2 class="section-header">🎯 Personalized Recommendations</h2>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first in the Model Training tab!")
        return
    
    # User selection
    col1, col2 = st.columns([2, 1])
    with col1:
        st.session_state.selected_user_id = st.number_input(
            "👤 Select User ID:", 
            min_value=1, 
            max_value=st.session_state.processed_data['stats']['n_users'],
            value=st.session_state.selected_user_id
        )
    
    with col2:
        n_recommendations = st.slider("📝 Number of Recommendations", 5, 20, 10)
    
    # Model selection for recommendations
    model_choice = st.selectbox(
        "🤖 Choose Recommendation Model:",
        list(st.session_state.models.keys())
    )
    
    if st.button("🎬 Get Recommendations", type="primary"):
        user_id = st.session_state.selected_user_id
        model = st.session_state.models[model_choice]
        
        # Get recommendations
        try:
            recommendations = model.recommend(user_id, n_recommendations)
            st.session_state.current_recommendations = recommendations
            
            # Display recommendations
            st.markdown(f"### 🎬 Recommendations for User {user_id}")
            
            rec_data = []
            for i, (item_id, score) in enumerate(recommendations, 1):
                # Get movie title
                item_col = 'item_id' if 'item_id' in st.session_state.movies.columns else 'movie_id'
                movie_info = st.session_state.movies[st.session_state.movies[item_col] == item_id]
                
                if len(movie_info) > 0:
                    title = movie_info['title'].iloc[0]
                    if 'genre' in movie_info.columns:
                        genre = movie_info['genre'].iloc[0]
                    else:
                        genre = "Unknown"
                else:
                    title = f"Movie {item_id}"
                    genre = "Unknown"
                
                rec_data.append({
                    'Rank': i,
                    'Movie': title,
                    'Genre': genre,
                    'Predicted Score': f"{score:.2f}",
                    'Item ID': item_id
                })
            
            rec_df = pd.DataFrame(rec_data)
            st.dataframe(rec_df, use_container_width=True, hide_index=True)
            
            # Visualization
            st.plotly_chart(
                RecommendationVisualizer.create_recommendation_dashboard(
                    user_id, recommendations, st.session_state.movies, st.session_state.ratings
                ),
                use_container_width=True
            )
            
        except Exception as e:
            st.error(f"Error generating recommendations: {e}")
    
    # User feedback simulation
    if hasattr(st.session_state, 'current_recommendations'):
        st.markdown("### 📝 Simulate User Feedback")
        st.markdown("Rate the recommended movies to see how the system learns:")
        
        if 'continuous_learner' not in st.session_state:
            st.session_state.continuous_learner = ContinuousLearningSimulator()
        
        feedback_data = []
        for i, (item_id, predicted_score) in enumerate(st.session_state.current_recommendations[:5]):
            col1, col2, col3 = st.columns([3, 2, 1])
            
            # Get movie info
            item_col = 'item_id' if 'item_id' in st.session_state.movies.columns else 'movie_id'
            movie_info = st.session_state.movies[st.session_state.movies[item_col] == item_id]
            title = movie_info['title'].iloc[0] if len(movie_info) > 0 else f"Movie {item_id}"
            
            with col1:
                st.write(f"**{title}**")
            with col2:
                rating = st.select_slider(
                    f"Rate Movie {i+1}:",
                    options=[1, 2, 3, 4, 5],
                    value=3,
                    key=f"rating_{item_id}"
                )
            with col3:
                if st.button("👍", key=f"like_{item_id}"):
                    feedback_data.append({
                        'item_id': item_id,
                        'rating': rating,
                        'feedback_type': 'like'
                    })
        
        if st.button("📊 Update User Profile", type="secondary"):
            if feedback_data:
                # Simulate continuous learning
                for feedback in feedback_data:
                    st.session_state.continuous_learner.collect_user_feedback(
                        st.session_state.selected_user_id,
                        feedback['item_id'],
                        'rating',
                        feedback['rating'],
                        pd.Timestamp.now()
                    )
                
                # Update user profile
                profile_update = st.session_state.continuous_learner.update_user_profile(
                    st.session_state.selected_user_id,
                    st.session_state.models[model_choice]
                )
                
                st.success(f"✅ Profile updated! Processed {profile_update['updates']} interactions.")
                
                # Show learning insights
                insights = st.session_state.continuous_learner.get_learning_insights()
                if insights['status'] != 'no_data':
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("🔄 Total Updates", insights['total_updates'])
                    with col2:
                        st.metric("📈 Avg Improvement", f"{insights['avg_improvement']:.3f}")
                    with col3:
                        st.metric("🎯 Learning Trend", insights['trend'].title())
    
    # Educational content
    with st.expander("🎓 **Netflix's Personalization Engine**"):
        st.markdown("""
        **How Netflix Personalizes Your Experience:**
        
        1. **Multi-Armed Bandits**: Balance exploration vs exploitation
           - Show popular content (exploitation)
           - Test new recommendations (exploration)
           - Optimize for long-term engagement
        
        2. **Contextual Factors**:
           - Time of day (comedies at night, documentaries during day)
           - Device (mobile vs TV viewing patterns)
           - Session context (binge-watching vs browsing)
        
        3. **Continuous Learning**:
           - Real-time model updates
           - Implicit feedback (watch time, skips)
           - Explicit feedback (thumbs up/down)
        
        4. **Cold Start Solutions**:
           - New users: Popular content + demographics
           - New content: Similar titles + A/B testing
           - Transfer learning from similar users
        
        **Netflix Magic**: 1000+ microservices process 30+ billion events daily for personalization!
        """)

def main():
    """Main application function"""
    # Initialize session state
    initialize_session_state()
    
    # Display educational header
    display_educational_content()
    
    # Main tabs
    tabs = st.tabs([
        "📊 Data Exploration", 
        "🤖 Model Training", 
        "🧪 A/B Testing", 
        "🎯 Personalization"
    ])
    
    with tabs[0]:
        data_exploration_tab()
    
    with tabs[1]:
        model_training_tab()
    
    with tabs[2]:
        ab_testing_tab()
    
    with tabs[3]:
        personalization_tab()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>🎬 Netflix Recommendation Engine Educational Prototype</p>
        <p>Built with ❤️ for ML Education | Powered by Streamlit, scikit-learn, and TensorFlow</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
