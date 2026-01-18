"""Models package containing ML algorithms and prediction models."""

from .linear_regression import LinearRegression
from .rent_prediction_model import RentPredictionModel

__all__ = ["LinearRegression", "RentPredictionModel"]