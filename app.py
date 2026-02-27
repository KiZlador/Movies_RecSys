#!/usr/bin/env python3

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / 'src'))

try:
    from Recommender import MovieRecSys
except ImportError:
    sys.exit(1)

def main():
    try:
        recommender = MovieRecSys('model/movie_recommendation_model.pkl')
    except FileNotFoundError as e:
        print("Model does not exists")
        return
    
    while True:
        try:
            print("\n" + "-"*50)
            user_input = input("Enter film name: ").strip()
            
            if not user_input:
                break
            
            result = recommender.find_similar_movies(user_input, n=15)
            
            if result['success']:
                recommender.print_recommendations(result)
            else:
                print(f"\n{result['error']}")
                
                if result.get('suggestions'):
                    print("\nSimmilar:")
                    for s in result['suggestions']:
                        print(f"  • {s}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nError")

if __name__ == "__main__":
    main()