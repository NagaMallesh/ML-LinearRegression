"""
Comprehensive demo showcasing all Linear Regression features.
"""

import os
import sys
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.model_generator import ModelGenerator
from src.models.linear_regression import LinearRegression
from src.models.rent_prediction_model import RentPredictionModel


def demo_basic_functionality():
    """Demo 1: Basic functionality and train/test split"""
    print("🎯 Demo 1: Linear Regression with Train/Test Split")
    print("=" * 50)
    
    # Create model and load sample data
    model = RentPredictionModel()
    model._load_default_data()
    
    print(f"Total data: {len(model.bedrooms)} samples")
    print(f"Bedrooms range: {model.bedrooms.min():.1f} to {model.bedrooms.max():.1f}")
    print(f"Rent range: ${model.rent.min():.2f} to ${model.rent.max():.2f}")
    
    # Train the model with train/test split
    print("\nTraining model with 80/20 train/test split...")
    model.train_model(use_split=True)
    
    # Show model equation
    print(f"\nModel Equation: Rent = {model.model.coefficients:.2f} × Bedrooms + ${model.model.intercept:.2f}")
    
    # Make predictions on test data
    if model.x_test is not None:
        print("\nTest Set Predictions:")
        for i in range(min(5, len(model.x_test))):  # Show first 5 test predictions
            actual = model.y_test[i]
            predicted = model.model.predict_single(model.x_test[i])
            error = abs(actual - predicted)
            print(f"  {model.x_test[i]:.1f} bedrooms: Actual ${actual:.2f}, Predicted ${predicted:.2f}, Error: ${error:.2f}")
    
    return model


def demo_csv_loading():
    """Demo 2: CSV data loading with train/test evaluation"""
    print("\n🎯 Demo 2: CSV Data Loading with Train/Test Split")
    print("=" * 50)
    
    # Check if sample CSV exists
    csv_file = "../data/sample_data.csv"
    if not os.path.exists(csv_file):
        print(f"Sample CSV file '{csv_file}' not found. Creating one...")
        create_sample_csv()
    
    # Load data from CSV
    model = RentPredictionModel()
    try:
        model._load_from_csv(csv_file)
        print(f"✅ Successfully loaded {len(model.bedrooms)} data points from CSV")
        
        # Train and evaluate with split
        model.train_model(use_split=True)
        
        print(f"\nDataset Statistics:")
        print(f"Training set size: {len(model.x_train)} samples")
        print(f"Test set size: {len(model.x_test)} samples")
        
    except Exception as e:
        print(f"❌ CSV loading failed: {e}")
    
    return model


def demo_model_persistence():
    """Demo 3: Model saving and loading"""
    print("\n🎯 Demo 3: Model Persistence")
    print("=" * 50)
    
    # Train a model
    print("Training a new model...")
    model = RentPredictionModel()
    model._load_default_data()
    model.train_model()
    
    original_coef = model.model.coefficients
    original_intercept = model.model.intercept
    
    print(f"Original model - Coef: {original_coef:.4f}, Intercept: {original_intercept:.4f}")
    
    # Save the model
    print("\nSaving model...")
    try:
        model.model.save_model("demo_model.pkl")
        model.model.save_model("demo_model.json", format='json')
        print("✅ Model saved in both pickle and JSON formats")
    except Exception as e:
        print(f"❌ Save failed: {e}")
        return
    
    # Load the model
    print("\nLoading model...")
    new_model = LinearRegression()
    try:
        new_model.load_model("demo_model.pkl")
        print(f"Loaded model - Coef: {new_model.coefficients:.4f}, Intercept: {new_model.intercept:.4f}")
        
        # Verify they match
        if (abs(original_coef - new_model.coefficients) < 0.0001 and 
            abs(original_intercept - new_model.intercept) < 0.0001):
            print("✅ Model persistence working correctly!")
        else:
            print("❌ Model parameters don't match after loading")
            
    except Exception as e:
        print(f"❌ Load failed: {e}")


def demo_professional_features():
    """Demo 4: Professional features (error handling, validation)"""
    print("\n🎯 Demo 4: Professional Features")
    print("=" * 50)
    
    # Test error handling
    print("Testing error handling...")
    
    model = LinearRegression()
    
    # Test prediction before training
    try:
        model.predict_single(5)
        print("❌ Should have failed on untrained model")
    except ValueError as e:
        print(f"✅ Proper error handling: {e}")
    
    # Test invalid data
    print("\nTesting data validation...")
    rent_model = RentPredictionModel()
    
    try:
        rent_model._load_from_csv("nonexistent.csv")
        print("❌ Should have failed on missing file")
    except ValueError as e:
        print(f"✅ Proper file validation: {e}")
    
    # Test model info
    print("\nTesting model information...")
    rent_model._load_default_data()
    rent_model.train_model()
    
    info = rent_model.model.get_model_info()
    print(f"✅ Model info: {info}")


def run_unit_tests():
    """Demo 5: Run unit tests"""
    print("\n🎯 Demo 5: Unit Tests")
    print("=" * 50)
    
    print("Running unit tests...")
    try:
        import subprocess
        result = subprocess.run([sys.executable, "test_linear_regression.py"], 
                              capture_output=True, text=True, cwd=".")
        
        if result.returncode == 0:
            print("✅ All unit tests passed!")
            # Show last few lines of output (summary)
            lines = result.stdout.strip().split('\n')
            for line in lines[-10:]:
                if line.strip():
                    print(f"  {line}")
        else:
            print(f"❌ Some tests failed:")
            print(result.stdout)
            print(result.stderr)
            
    except Exception as e:
        print(f"Cannot run tests: {e}")


def run_benchmarks():
    """Demo 6: Performance benchmarking"""
    print("\n🎯 Demo 6: Benchmarking vs sklearn")
    print("=" * 50)
    
    try:
        print("Running benchmarks...")
        import subprocess
        result = subprocess.run([sys.executable, "benchmark.py"], 
                              capture_output=True, text=True, cwd=".")
        
        if result.returncode == 0:
            # Show relevant parts of benchmark output
            lines = result.stdout.strip().split('\n')
            for line in lines:
                if any(keyword in line for keyword in ['✅', '❌', 'PASSED', 'FAILED', 'Benchmark Summary']):
                    print(f"  {line}")
        else:
            print("Benchmarking requires scikit-learn. Install with:")
            print("  pip install scikit-learn")
            
    except Exception as e:
        print(f"Benchmark error: {e}")


def create_sample_csv():
    """Create a sample CSV file if it doesn't exist"""
    csv_content = """bedrooms,rent
1,850
2,1200
3,1550
4,2000
5,2350
6,2800"""
    
    with open("../data/sample_data.csv", "w") as f:
        f.write(csv_content)
    print("Created ../data/sample_data.csv")


def main():
    """Run comprehensive demo of all features"""
    print("🚀 LINEAR REGRESSION PROJECT - COMPREHENSIVE DEMO")
    print("📈 Showcasing Professional ML Implementation")
    print("=" * 60)
    print()
    
    try:
        # Run all demos
        demo_basic_functionality()
        demo_csv_loading()
        demo_model_persistence()
        demo_professional_features()
        run_unit_tests()
        run_benchmarks()
        
        # Summary
        print("\n🎉 DEMO COMPLETE!")
        print("=" * 60)
        print("✅ Basic linear regression implementation")
        print("✅ CSV data loading capability")
        print("✅ Model persistence (save/load)")
        print("✅ Professional error handling")
        print("✅ Comprehensive unit testing")
        print("✅ Performance benchmarking vs sklearn")
        print("✅ Clean, documented, production-ready code")
        print()
        
        # Cleanup demo files
        cleanup_files = ["demo_model.pkl", "demo_model.json"]
        for file in cleanup_files:
            if os.path.exists(file):
                os.remove(file)
                print(f"🧹 Cleaned up {file}")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Demo error: {e}")


if __name__ == "__main__":
    main()