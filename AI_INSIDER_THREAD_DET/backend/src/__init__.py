"""
Backend source package for Insider Threat Detection API.
"""

__version__ = "1.0.0"
__author__ = "AI Insider Threat Detection Team"

from .preprocess import RealTimePreprocessor, preprocess_dataframe, preprocess_csv_file
from .predict import InsiderThreatPredictor, predict_from_dataframe, predict_from_csv

__all__ = [
    "RealTimePreprocessor",
    "preprocess_dataframe", 
    "preprocess_csv_file",
    "InsiderThreatPredictor",
    "predict_from_dataframe",
    "predict_from_csv"
]
