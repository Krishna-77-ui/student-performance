"""OPTIONAL: retrain the models (the project already ships with trained models).

    python train.py
"""
from core import train_all

if __name__ == "__main__":
    train_all()
    print("\nDone. Models saved in the 'models' folder.")
