"""
Linear Regression Package

A complete implementation of linear regression from scratch for rent prediction.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .models.linear_regression import LinearRegression
from .models.rent_prediction_model import RentPredictionModel
from .utils.model_generator import ModelGenerator

__all__ = ["LinearRegression", "RentPredictionModel", "ModelGenerator"]