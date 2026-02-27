import pickle
import difflib
import os
from pathlib import Path
import pandas as pd
import numpy as np
import warnings


warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
class MovieRecSys:
    
    def __init__(self, model_path=None):
                
        if model_path is None or not Path(model_path).exists():
            raise FileNotFoundError(
                "Model was not found."
            )
        
        self.model_path = model_path
        self.load_model()
    
    def load_model(self):
        
        print(f"Loading {self.model_path}...")
        
        with open(self.model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.movies = model_data['movies']
        self.similarity = model_data['similarity']
        self.vectorizer = model_data.get('vectorizer', None)
        self.feature_vectors = model_data.get('feature_vectors', None)
        
        self.titles_list = self.movies['title'].tolist()
        
        print(f"Model loaded!")
    
    def find_similar_movies(self, movie_name, n=10):
        matches = difflib.get_close_matches(movie_name, self.titles_list, n=3, cutoff=0.5)
        
        if not matches:
            return {
                'success': False,
                'error': f"Film '{movie_name}' was not found",
                'suggestions': []
            }
        
        matched_title = matches[0]
        
        movie_indices = self.movies[self.movies['title'] == matched_title]['index'].values
        
        movie_idx = movie_indices[0]
        
        similarity_scores = list(enumerate(self.similarity[movie_idx]))
        sorted_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
        
        recommendations = []
        count = 0
        
        for idx, score in sorted_movies:
            if count >= n:
                break
            
            title = self.movies[self.movies['index'] == idx]['title'].values[0]
            
            
            recommendations.append({
                'title': title,
                'similarity': round(float(score), 3)
            })
            count += 1
        
        return {
            'success': True,
            'input': movie_name,
            'matched': matched_title,
            'recommendations': recommendations,
            'total_found': len(recommendations)
        }
    
    def print_recommendations(self, result):
        if not result['success']:
            print(result['error'])
            
            if result.get('suggestions'):
                print('Simmilar:\n')
                for s in result['suggestions']:
                    print(f"  • {s}")
            return
        
        print(f"\n  TOP-{result['total_found']} Simmilar films:\n")
        
        for i, rec in enumerate(result['recommendations'], 1):
            # Визуальная шкала схожести
            bar = "█" * int(rec['similarity'] * 20)
            print(f"{i:2}. {rec['title'][:45]:45} {rec['similarity']:.3f} {bar}")
        