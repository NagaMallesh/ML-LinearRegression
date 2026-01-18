"""
Unit tests for Linear Regression implementation.
"""

import unittest
import numpy as np
import sys
import os

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.linear_regression import LinearRegression
from src.models.rent_prediction_model import RentPredictionModel


class TestLinearRegression(unittest.TestCase):
    """Test cases for LinearRegression class."""
    
    def setUp(self):
        """Set up test fixtures before each test method."""
        self.model = LinearRegression()
        
        # Simple test data that should result in perfect linear relationship
        self.x_simple = np.array([1, 2, 3, 4, 5])
        self.y_simple = np.array([2, 4, 6, 8, 10])  # y = 2x
        
        # More complex test data
        self.x_complex = np.array([1, 2, 3, 4, 5, 6])
        self.y_complex = np.array([800, 1200, 1600, 2000, 2400, 2800])
    
    def test_predict_single_untrained_model(self):
        """Test that predict_single raises error on untrained model."""
        with self.assertRaises(ValueError) as context:
            self.model.predict_single(5)
        
        self.assertIn("Model not trained", str(context.exception))
    
    def test_predict_basic(self):
        """Test basic prediction functionality."""
        result = self.model.predict(2, 5, 3)  # m=2, x=5, c=3
        expected = 2 * 5 + 3  # 13
        self.assertEqual(result, expected)
    
    def test_mse_calculation(self):
        """Test Mean Squared Error calculation."""
        x = np.array([1, 2, 3])
        y_actual = np.array([2, 4, 6])
        
        # Perfect prediction (m=2, c=0)
        mse_perfect = self.model.mse(x, y_actual, 2, 0)
        self.assertAlmostEqual(mse_perfect, 0, places=10)
        
        # Imperfect prediction
        mse_imperfect = self.model.mse(x, y_actual, 1, 1)  # y_pred = [2, 3, 4]
        expected_mse = np.mean([0, 1, 4])  # errors: [0, 1, 2], squared: [0, 1, 4]
        self.assertAlmostEqual(mse_imperfect, expected_mse, places=10)
    
    def test_compute_gradients(self):
        """Test gradient computation."""
        x = np.array([1, 2, 3])
        y = np.array([2, 4, 6])
        
        # At perfect solution (m=2, c=0), gradients should be near zero
        dm, dc = self.model.compute_gradients(x, y, 2, 0)
        self.assertAlmostEqual(dm, 0, places=10)
        self.assertAlmostEqual(dc, 0, places=10)
    
    def test_fit_simple_data(self):
        """Test model training on simple linear data."""
        # Train on perfect linear data
        self.model.fit(self.x_simple, self.y_simple, learning_rate=0.01, n_iterations=1000)
        
        # Check that model learns the correct parameters (approximately)
        self.assertAlmostEqual(self.model.coefficients, 2.0, places=1)
        self.assertAlmostEqual(self.model.intercept, 0.0, places=1)
    
    def test_fit_complex_data(self):
        """Test model training on more complex data."""
        self.model.fit(self.x_complex, self.y_complex, learning_rate=0.01, n_iterations=1000)
        
        # Should have reasonable parameters
        self.assertIsNotNone(self.model.coefficients)
        self.assertIsNotNone(self.model.intercept)
        
        # R² should be high for this linear data
        r2 = self.model.r_squared(self.x_complex, self.y_complex)
        self.assertGreater(r2, 0.9)
    
    def test_r_squared_untrained_model(self):
        """Test R-squared calculation on untrained model."""
        with self.assertRaises(ValueError):
            self.model.r_squared(self.x_simple, self.y_simple)
    
    def test_r_squared_perfect_fit(self):
        """Test R-squared on perfect linear data."""
        self.model.fit(self.x_simple, self.y_simple, learning_rate=0.01, n_iterations=1000)
        r2 = self.model.r_squared(self.x_simple, self.y_simple)
        
        # Should be very close to 1.0 for perfect linear data
        self.assertGreater(r2, 0.99)
    
    def test_predict_single_after_training(self):
        """Test prediction after model is trained."""
        self.model.fit(self.x_simple, self.y_simple, learning_rate=0.01, n_iterations=1000)
        
        # Test prediction
        prediction = self.model.predict_single(6)
        expected = 12  # Should be close to 2*6 = 12
        self.assertAlmostEqual(prediction, expected, places=0)


class TestRentPredictionModel(unittest.TestCase):
    """Test cases for RentPredictionModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.rent_model = RentPredictionModel()
    
    def test_initialization(self):
        """Test proper initialization of model."""
        self.assertIsNone(self.rent_model.model)
        self.assertIsNone(self.rent_model.bedrooms)
        self.assertIsNone(self.rent_model.rent)
    
    def test_load_default_data(self):
        """Test loading default data."""
        self.rent_model._load_default_data()
        
        self.assertIsNotNone(self.rent_model.bedrooms)
        self.assertIsNotNone(self.rent_model.rent)
        self.assertEqual(len(self.rent_model.bedrooms), len(self.rent_model.rent))
        # Should have more than 30 data points for meaningful train/test split
        self.assertGreater(len(self.rent_model.bedrooms), 30)
    
    def test_train_model_with_default_data(self):
        """Test model training with default data and train/test split."""
        self.rent_model._load_default_data()
        self.rent_model.train_model(use_split=True)
        
        self.assertIsNotNone(self.rent_model.model)
        self.assertIsNotNone(self.rent_model.model.coefficients)
        self.assertIsNotNone(self.rent_model.model.intercept)
        
        # Check that train/test split was performed
        self.assertIsNotNone(self.rent_model.x_train)
        self.assertIsNotNone(self.rent_model.y_train)
        self.assertIsNotNone(self.rent_model.x_test)
        self.assertIsNotNone(self.rent_model.y_test)
    
    def test_train_test_split_functionality(self):
        """Test train/test split functionality."""
        self.rent_model._load_default_data()
        original_size = len(self.rent_model.bedrooms)
        
        # Perform split
        self.rent_model.train_test_split(test_size=0.2)
        
        # Check sizes
        expected_test_size = int(original_size * 0.2)
        expected_train_size = original_size - expected_test_size
        
        self.assertEqual(len(self.rent_model.x_test), expected_test_size)
        self.assertEqual(len(self.rent_model.x_train), expected_train_size)
        self.assertEqual(len(self.rent_model.y_test), expected_test_size)
        self.assertEqual(len(self.rent_model.y_train), expected_train_size)
        
        # Check that all data is accounted for
        total_split_size = len(self.rent_model.x_train) + len(self.rent_model.x_test)
        self.assertEqual(total_split_size, original_size)
    
    def test_predict_rent_untrained(self):
        """Test prediction on untrained model."""
        with self.assertRaises(ValueError):
            self.rent_model.predict_rent(3)
    
    def test_predict_rent_trained(self):
        """Test prediction on trained model."""
        self.rent_model._load_default_data()
        self.rent_model.train_model()
        
        prediction = self.rent_model.predict_rent(3)
        self.assertIsInstance(prediction, (int, float, np.number))
        self.assertGreater(prediction, 0)  # Rent should be positive
    
    def test_csv_loading_functionality(self):
        """Test CSV loading method exists and handles errors."""
        # Test with non-existent file
        with self.assertRaises(ValueError):
            self.rent_model._load_from_csv("nonexistent.csv")
    
    def test_train_test_split_no_data(self):
        """Test train_test_split raises error when no data is loaded."""
        with self.assertRaises(ValueError):
            self.rent_model.train_test_split()


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def test_end_to_end_workflow(self):
        """Test complete workflow from data loading to prediction with train/test split."""
        model = RentPredictionModel()
        
        # Load default data
        model._load_default_data()
        
        # Train model with split
        model.train_model(use_split=True)
        
        # Verify train/test split was performed
        self.assertIsNotNone(model.x_train)
        self.assertIsNotNone(model.x_test)
        
        # Make prediction
        prediction = model.predict_rent(3)
        
        # Verify reasonable prediction
        self.assertGreater(prediction, 1000)  # Should be reasonable rent amount
        self.assertLess(prediction, 5000)     # Should not be too high
        
        # Test that we can evaluate on test set
        if len(model.x_test) > 0:
            test_r2 = model.model.r_squared(model.x_test, model.y_test)
            self.assertIsInstance(test_r2, (int, float, np.number))
    
    def test_train_test_split_reproducibility(self):
        """Test that train/test splits are reproducible with same random seed."""
        model1 = RentPredictionModel()
        model1._load_default_data()
        model1.train_test_split(random_state=42)
        
        model2 = RentPredictionModel()
        model2._load_default_data()
        model2.train_test_split(random_state=42)
        
        # Should have identical splits with same random seed
        np.testing.assert_array_equal(model1.x_train, model2.x_train)
        np.testing.assert_array_equal(model1.x_test, model2.x_test)


if __name__ == '__main__':
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add test cases
    suite.addTest(unittest.makeSuite(TestLinearRegression))
    suite.addTest(unittest.makeSuite(TestRentPredictionModel))
    suite.addTest(unittest.makeSuite(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print(f"{'='*50}")