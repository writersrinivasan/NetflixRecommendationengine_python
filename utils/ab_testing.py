"""
A/B Testing utilities for recommendation systems
"""
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Any
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

class ABTestFramework:
    """
    A/B Testing framework for recommendation systems
    """
    
    def __init__(self):
        self.experiments = {}
        self.results = {}
    
    def create_experiment(self, experiment_name: str, model_a: Any, model_b: Any, 
                         model_a_name: str = "Model A", model_b_name: str = "Model B"):
        """Create a new A/B test experiment"""
        self.experiments[experiment_name] = {
            'model_a': model_a,
            'model_b': model_b,
            'model_a_name': model_a_name,
            'model_b_name': model_b_name,
            'metrics_a': [],
            'metrics_b': [],
            'user_assignments': {}  # Track which users see which model
        }
    
    def assign_user_to_variant(self, experiment_name: str, user_id: int, 
                              assignment_probability: float = 0.5) -> str:
        """Randomly assign user to variant A or B"""
        if experiment_name not in self.experiments:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        # Use user_id as seed for consistent assignment
        np.random.seed(user_id)
        variant = 'A' if np.random.random() < assignment_probability else 'B'
        
        self.experiments[experiment_name]['user_assignments'][user_id] = variant
        return variant
    
    def get_recommendations_for_user(self, experiment_name: str, user_id: int, 
                                   n_recommendations: int = 10) -> Tuple[List, str]:
        """Get recommendations for a user based on their A/B test assignment"""
        if experiment_name not in self.experiments:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        variant = self.assign_user_to_variant(experiment_name, user_id)
        experiment = self.experiments[experiment_name]
        
        if variant == 'A':
            model = experiment['model_a']
        else:
            model = experiment['model_b']
        
        try:
            recommendations = model.recommend(user_id, n_recommendations)
        except:
            recommendations = [(i, 3.0) for i in range(1, n_recommendations + 1)]
        
        return recommendations, variant
    
    def record_user_interaction(self, experiment_name: str, user_id: int, 
                               item_id: int, interaction_type: str, value: float = 1.0):
        """Record user interaction (click, rating, etc.) for A/B test analysis"""
        if experiment_name not in self.experiments:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        experiment = self.experiments[experiment_name]
        variant = experiment['user_assignments'].get(user_id, 'A')
        
        interaction_data = {
            'user_id': user_id,
            'item_id': item_id,
            'interaction_type': interaction_type,
            'value': value,
            'variant': variant
        }
        
        if variant == 'A':
            experiment['metrics_a'].append(interaction_data)
        else:
            experiment['metrics_b'].append(interaction_data)
    
    def calculate_experiment_metrics(self, experiment_name: str) -> Dict:
        """Calculate key metrics for A/B test analysis"""
        if experiment_name not in self.experiments:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        experiment = self.experiments[experiment_name]
        metrics_a = pd.DataFrame(experiment['metrics_a'])
        metrics_b = pd.DataFrame(experiment['metrics_b'])
        
        results = {
            'model_a_name': experiment['model_a_name'],
            'model_b_name': experiment['model_b_name'],
            'total_users_a': len(set(metrics_a['user_id'])) if len(metrics_a) > 0 else 0,
            'total_users_b': len(set(metrics_b['user_id'])) if len(metrics_b) > 0 else 0,
            'total_interactions_a': len(metrics_a),
            'total_interactions_b': len(metrics_b)
        }
        
        # Calculate engagement metrics
        if len(metrics_a) > 0:
            results['avg_rating_a'] = metrics_a[metrics_a['interaction_type'] == 'rating']['value'].mean()
            results['click_through_rate_a'] = len(metrics_a[metrics_a['interaction_type'] == 'click']) / results['total_users_a'] if results['total_users_a'] > 0 else 0
        else:
            results['avg_rating_a'] = 0
            results['click_through_rate_a'] = 0
        
        if len(metrics_b) > 0:
            results['avg_rating_b'] = metrics_b[metrics_b['interaction_type'] == 'rating']['value'].mean()
            results['click_through_rate_b'] = len(metrics_b[metrics_b['interaction_type'] == 'click']) / results['total_users_b'] if results['total_users_b'] > 0 else 0
        else:
            results['avg_rating_b'] = 0
            results['click_through_rate_b'] = 0
        
        # Statistical significance test
        if len(metrics_a) > 0 and len(metrics_b) > 0:
            ratings_a = metrics_a[metrics_a['interaction_type'] == 'rating']['value']
            ratings_b = metrics_b[metrics_b['interaction_type'] == 'rating']['value']
            
            if len(ratings_a) > 1 and len(ratings_b) > 1:
                t_stat, p_value = stats.ttest_ind(ratings_a, ratings_b)
                results['statistical_significance'] = {
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'is_significant': p_value < 0.05
                }
            else:
                results['statistical_significance'] = {
                    't_statistic': 0,
                    'p_value': 1.0,
                    'is_significant': False
                }
        else:
            results['statistical_significance'] = {
                't_statistic': 0,
                'p_value': 1.0,
                'is_significant': False
            }
        
        self.results[experiment_name] = results
        return results
    
    def simulate_user_interactions(self, experiment_name: str, n_users: int = 1000, 
                                 interaction_probability: float = 0.1):
        """Simulate user interactions for A/B testing"""
        if experiment_name not in self.experiments:
            raise ValueError(f"Experiment {experiment_name} not found")
        
        np.random.seed(42)  # For reproducible results
        
        for user_id in range(1, n_users + 1):
            # Get recommendations for user
            recommendations, variant = self.get_recommendations_for_user(experiment_name, user_id, 10)
            
            # Simulate interactions based on recommendation quality
            for item_id, predicted_score in recommendations:
                # Probability of interaction based on predicted score
                interaction_prob = interaction_probability * (predicted_score / 5.0)
                
                if np.random.random() < interaction_prob:
                    # Record click
                    self.record_user_interaction(experiment_name, user_id, item_id, 'click', 1.0)
                    
                    # Probability of rating after click
                    if np.random.random() < 0.3:
                        # Generate rating based on predicted score with some noise
                        actual_rating = np.clip(
                            predicted_score + np.random.normal(0, 0.5), 1, 5
                        )
                        self.record_user_interaction(experiment_name, user_id, item_id, 'rating', actual_rating)
    
    def get_experiment_summary(self, experiment_name: str) -> str:
        """Get a text summary of the A/B test results"""
        if experiment_name not in self.results:
            return "No results available. Please run calculate_experiment_metrics first."
        
        results = self.results[experiment_name]
        
        summary = f"""
        ## A/B Test Results: {experiment_name}
        
        ### Sample Sizes
        - **{results['model_a_name']}**: {results['total_users_a']} users, {results['total_interactions_a']} interactions
        - **{results['model_b_name']}**: {results['total_users_b']} users, {results['total_interactions_b']} interactions
        
        ### Key Metrics
        - **Average Rating**
          - {results['model_a_name']}: {results['avg_rating_a']:.3f}
          - {results['model_b_name']}: {results['avg_rating_b']:.3f}
          - **Difference**: {(results['avg_rating_b'] - results['avg_rating_a']):.3f}
        
        - **Click-Through Rate**
          - {results['model_a_name']}: {results['click_through_rate_a']:.3f}
          - {results['model_b_name']}: {results['click_through_rate_b']:.3f}
          - **Difference**: {(results['click_through_rate_b'] - results['click_through_rate_a']):.3f}
        
        ### Statistical Significance
        - **p-value**: {results['statistical_significance']['p_value']:.4f}
        - **Statistically Significant**: {'Yes' if results['statistical_significance']['is_significant'] else 'No'}
        
        ### Recommendation
        """
        
        if results['statistical_significance']['is_significant']:
            winner = results['model_a_name'] if results['avg_rating_a'] > results['avg_rating_b'] else results['model_b_name']
            summary += f"**{winner}** shows statistically significant better performance. Consider rolling out to all users."
        else:
            summary += "No statistically significant difference detected. Continue testing with larger sample size or try different models."
        
        return summary
    
    def create_ab_test_visualization(self, experiment_name: str) -> go.Figure:
        """Create visualization comparing A/B test results"""
        if experiment_name not in self.results:
            return go.Figure().add_annotation(text="No results available")
        
        results = self.results[experiment_name]
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Average Rating Comparison', 'Click-Through Rate Comparison',
                          'Sample Size Comparison', 'Statistical Test Results'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "indicator"}]]
        )
        
        # Average rating comparison
        fig.add_trace(
            go.Bar(
                x=[results['model_a_name'], results['model_b_name']],
                y=[results['avg_rating_a'], results['avg_rating_b']],
                marker_color=['lightblue', 'lightcoral'],
                name='Average Rating'
            ),
            row=1, col=1
        )
        
        # Click-through rate comparison
        fig.add_trace(
            go.Bar(
                x=[results['model_a_name'], results['model_b_name']],
                y=[results['click_through_rate_a'], results['click_through_rate_b']],
                marker_color=['lightgreen', 'orange'],
                name='CTR'
            ),
            row=1, col=2
        )
        
        # Sample size comparison
        fig.add_trace(
            go.Bar(
                x=[results['model_a_name'], results['model_b_name']],
                y=[results['total_users_a'], results['total_users_b']],
                marker_color=['purple', 'yellow'],
                name='Users'
            ),
            row=2, col=1
        )
        
        # Statistical significance indicator
        p_value = results['statistical_significance']['p_value']
        is_significant = results['statistical_significance']['is_significant']
        
        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=p_value,
                title={'text': "p-value"},
                gauge={
                    'axis': {'range': [None, 0.1]},
                    'bar': {'color': "red" if is_significant else "green"},
                    'steps': [
                        {'range': [0, 0.05], 'color': "lightgray"},
                        {'range': [0.05, 0.1], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 0.05
                    }
                }
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text=f"A/B Test Dashboard: {experiment_name}",
            showlegend=False,
            height=700
        )
        
        return fig


class ContinuousLearningSimulator:
    """
    Simulate continuous learning and model updates
    """
    
    def __init__(self):
        self.user_feedback_history = {}
        self.model_performance_history = []
    
    def collect_user_feedback(self, user_id: int, item_id: int, feedback_type: str, 
                             feedback_value: float, timestamp: pd.Timestamp):
        """Collect user feedback for continuous learning"""
        if user_id not in self.user_feedback_history:
            self.user_feedback_history[user_id] = []
        
        feedback = {
            'item_id': item_id,
            'feedback_type': feedback_type,  # 'rating', 'like', 'dislike', 'skip'
            'feedback_value': feedback_value,
            'timestamp': timestamp
        }
        
        self.user_feedback_history[user_id].append(feedback)
    
    def update_user_profile(self, user_id: int, model: Any) -> Dict:
        """Update user profile based on recent feedback"""
        if user_id not in self.user_feedback_history:
            return {'status': 'no_feedback', 'updates': 0}
        
        recent_feedback = self.user_feedback_history[user_id][-10:]  # Last 10 interactions
        
        # Analyze feedback patterns
        positive_feedback = [f for f in recent_feedback if f['feedback_value'] >= 4]
        negative_feedback = [f for f in recent_feedback if f['feedback_value'] <= 2]
        
        updates = {
            'positive_items': [f['item_id'] for f in positive_feedback],
            'negative_items': [f['item_id'] for f in negative_feedback],
            'feedback_trend': 'positive' if len(positive_feedback) > len(negative_feedback) else 'negative',
            'engagement_level': len(recent_feedback)
        }
        
        return {'status': 'updated', 'updates': len(recent_feedback), 'profile_changes': updates}
    
    def simulate_online_learning(self, model: Any, new_interactions: List[Dict], 
                                learning_rate: float = 0.01) -> Dict:
        """Simulate online learning with new user interactions"""
        performance_before = self._evaluate_model_performance(model)
        
        # Simulate model update (in practice, this would retrain the model)
        # For simulation, we'll just track performance changes
        
        # Random performance change based on feedback quality
        feedback_quality = np.mean([interaction['rating'] for interaction in new_interactions if 'rating' in interaction])
        performance_change = (feedback_quality - 3.0) * 0.01  # Small change based on feedback
        
        performance_after = {
            'precision': performance_before['precision'] + performance_change,
            'recall': performance_before['recall'] + performance_change,
            'user_satisfaction': performance_before['user_satisfaction'] + performance_change
        }
        
        self.model_performance_history.append({
            'timestamp': pd.Timestamp.now(),
            'performance_before': performance_before,
            'performance_after': performance_after,
            'n_interactions': len(new_interactions),
            'learning_rate': learning_rate
        })
        
        return {
            'performance_improvement': performance_change,
            'new_performance': performance_after,
            'interactions_processed': len(new_interactions)
        }
    
    def _evaluate_model_performance(self, model: Any) -> Dict:
        """Simulate model performance evaluation"""
        # In practice, this would evaluate the model on a test set
        # For simulation, return random but realistic metrics
        return {
            'precision': np.random.uniform(0.15, 0.25),
            'recall': np.random.uniform(0.10, 0.20),
            'user_satisfaction': np.random.uniform(3.5, 4.2)
        }
    
    def get_learning_insights(self) -> Dict:
        """Get insights about the continuous learning process"""
        if not self.model_performance_history:
            return {'status': 'no_data'}
        
        performance_trend = []
        for entry in self.model_performance_history:
            improvement = entry['performance_after']['user_satisfaction'] - entry['performance_before']['user_satisfaction']
            performance_trend.append(improvement)
        
        return {
            'total_updates': len(self.model_performance_history),
            'avg_improvement': np.mean(performance_trend),
            'learning_velocity': np.std(performance_trend),
            'total_interactions_processed': sum(entry['interactions_processed'] for entry in self.model_performance_history),
            'trend': 'improving' if np.mean(performance_trend) > 0 else 'declining'
        }
