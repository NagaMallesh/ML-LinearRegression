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
    """Demo 2: CSV data loading with multi-feature support"""
    print("\n🎯 Demo 2: Enhanced CSV Data Loading (Multi-Feature)")
    print("=" * 50)
    print("🔍 FOCUS: Multi-Feature Linear Regression with Real Data")
    print("-" * 50)
    
    # Check if sample CSV exists
    csv_file = "data/sample_data.csv"
    if not os.path.exists(csv_file):
        print(f"Sample CSV file '{csv_file}' not found. Using default data...")
        model = RentPredictionModel()
        model._load_default_data()
    else:
        # Load data from enhanced CSV
        model = RentPredictionModel()
        try:
            model._load_from_csv(csv_file)
            
            if model.use_multi_features:
                print(f"\n🎉 MULTI-FEATURE SUCCESS! Loaded {len(model.rent)} data points")
                print(f"📊 Features used: {', '.join(model.feature_names)}")
                print(f"🚀 This is ADVANCED multi-feature regression!")
                
                # Show sample data
                print("\n📋 Sample Multi-Feature Data Points:")
                for i in range(min(3, len(model.rent))):
                    features = model.features[i]
                    rent = model.rent[i]
                    feature_str = ', '.join([f"{name}:{val:.1f}" for name, val in zip(model.feature_names, features)])
                    print(f"  📍 {feature_str} → Rent: ${rent:.2f}")
            else:
                print(f"✅ Successfully loaded {len(model.bedrooms)} data points (SINGLE-FEATURE) from CSV")
            
            # Train and evaluate with split
            model.train_model(use_split=True)
            
            # Make a sample prediction
            if model.use_multi_features:
                print("\n🎯 MULTI-FEATURE PREDICTION EXAMPLE:")
                print("=" * 40)
                # [bedrooms, sqft, location_score, amenities, furnished]
                sample_features = [2.5, 1300, 8.5, 4, 1]  # Nice 2.5BR furnished apartment
                feature_names = ['bedrooms', 'sqft', 'location', 'amenities', 'furnished']
                feature_display = ', '.join([f"{name}:{val}" for name, val in zip(feature_names, sample_features)])
                print(f"📊 Input: {feature_display}")
                prediction = model.predict_rent(sample_features)
                print(f"💰 Predicted Rent: ${prediction:.2f}")
            else:
                print("\nSample Single-Feature Prediction:")
                prediction = model.predict_rent(2.5)
            
            print(f"\nDataset Statistics:")
            print(f"Training set size: {len(model.x_train)} samples")
            print(f"Test set size: {len(model.x_test)} samples")
            
        except Exception as e:
            print(f"❌ CSV loading failed: {e}")
            return None
    
    return model


def demo_multi_features():
    """Demo 3: Multi-Feature Linear Regression"""
    print("\n🎯 Demo 3: Advanced Multi-Feature Linear Regression")
    print("=" * 50)
    print("🧠 FOCUS: 5-Feature Regression with Synthetic Data")
    print("🔬 Demonstrating feature impact analysis and model interpretability")
    print("-" * 50)
    
    print("Demonstrating advanced multi-feature rent prediction...")
    
    # Create sample multi-feature data
    print("Creating sample multi-feature dataset...")
    np.random.seed(42)
    
    n_samples = 20
    features = np.zeros((n_samples, 5))
    
    # Generate realistic features
    features[:, 0] = np.random.choice([1, 1.5, 2, 2.5, 3, 3.5, 4], n_samples)  # bedrooms
    features[:, 1] = features[:, 0] * 400 + np.random.normal(200, 100, n_samples)  # sqft
    features[:, 2] = np.random.uniform(6.0, 10.0, n_samples)  # location_score
    features[:, 3] = np.random.randint(1, 8, n_samples)  # amenities
    features[:, 4] = np.random.choice([0, 1], n_samples)  # furnished
    
    # Generate rent based on realistic relationship
    rent = (features[:, 0] * 300 +     # $300 per bedroom
            features[:, 1] * 0.8 +     # $0.80 per sqft
            features[:, 2] * 50 +      # $50 per location score point
            features[:, 3] * 25 +      # $25 per amenity
            features[:, 4] * 150 +     # $150 if furnished
            np.random.normal(0, 50, n_samples) + 200)  # base + noise
    
    print(f"Generated {n_samples} samples with realistic feature relationships")
    
    # Create and train model directly with features
    model = LinearRegression()
    costs = model.fit(features, rent, learning_rate=0.00001, n_iterations=2000)
    
    # Show model performance
    r2 = model.r_squared(features, rent)
    print(f"\nModel Performance: R² = {r2:.4f}")
    
    # Show feature coefficients
    feature_names = ['bedrooms', 'size_sqft', 'location_score', 'amenities', 'furnished']
    print(f"\n🧮 MULTI-FEATURE MODEL EQUATION:")
    print(f"📈 Rent = {model.intercept:.2f}", end="")
    for i, (name, coeff) in enumerate(zip(feature_names, model.coefficients)):
        sign = "+" if coeff >= 0 else ""
        print(f" {sign}{coeff:.2f}×{name}", end="")
    print()
    
    # Detailed equation evaluation examples
    print(f"\n🔍 EQUATION EVALUATION EXAMPLES:")
    print(f"📐 Let's see how this equation works with real data!")
    print("=" * 60)
    
    # Example cases for demonstration
    demo_cases = [
        {
            'name': '🏠 Small Studio Apartment',
            'features': [1, 500, 6.5, 1, 0],  # 1 bed, 500sqft, location 6.5, 1 amenity, not furnished
            'description': '1 bedroom, 500sqft, average location, basic amenities, unfurnished'
        },
        {
            'name': '🏢 Mid-Range 2BR Apartment', 
            'features': [2, 1200, 8.0, 4, 1],  # 2 bed, 1200sqft, location 8, 4 amenities, furnished
            'description': '2 bedrooms, 1200sqft, good location, nice amenities, furnished'
        },
        {
            'name': '🏰 Luxury 3BR Penthouse',
            'features': [3, 2000, 9.5, 7, 1],  # 3 bed, 2000sqft, location 9.5, 7 amenities, furnished  
            'description': '3 bedrooms, 2000sqft, prime location, luxury amenities, furnished'
        }
    ]
    
    coefficients = model.coefficients
    intercept = model.intercept
    
    for case in demo_cases:
        features_vals = case['features']
        print(f"\n{case['name']}")
        print(f"📝 {case['description']}")
        print(f"📊 Input: {dict(zip(feature_names, features_vals))}")
        print(f"🧮 Step-by-step Calculation:")
        print(f"   Rent = {intercept:.2f} (base)", end="")
        
        total_from_features = 0
        for i, (name, value, coef) in enumerate(zip(feature_names, features_vals, coefficients)):
            contribution = value * coef
            total_from_features += contribution
            print(f" + ({value}×{coef:.2f}={contribution:.2f})", end="")
        
        final_rent = intercept + total_from_features
        prediction = model.predict_single(np.array(features_vals))
        
        print(f"\n   Rent = {intercept:.2f} + {total_from_features:.2f} = ${final_rent:.2f}")
        print(f"✅ Model Prediction: ${prediction:.2f}")
        print("-" * 40)
    
    print(f"\n💡 Key Insights from the Equation:")
    print(f"   • Each bedroom adds ~${coefficients[0]:.0f} to rent")
    print(f"   • Each sqft adds ~${coefficients[1]:.2f} to rent") 
    print(f"   • Each location point adds ~${coefficients[2]:.0f} to rent")
    print(f"   • Each amenity adds ~${coefficients[3]:.0f} to rent")
    print(f"   • Being furnished adds ~${coefficients[4]:.0f} to rent")

    print(f"\nFeature Impact Analysis:")
    for name, coeff in zip(feature_names, model.coefficients):
        print(f"  {name:15}: ${coeff:8.2f} per unit")
    
    # Make sample predictions
    print(f"\nSample Predictions:")
    test_cases = [
        [2, 1000, 7.5, 3, 0],    # 2BR, 1000 sqft, score 7.5, 3 amenities, unfurnished
        [3, 1500, 9.0, 6, 1],    # 3BR, 1500 sqft, score 9.0, 6 amenities, furnished
        [1, 700, 8.0, 2, 0],     # 1BR, 700 sqft, score 8.0, 2 amenities, unfurnished
    ]
    
    for i, features_test in enumerate(test_cases, 1):
        pred = model.predict_single(features_test)
        print(f"  Case {i}: {features_test} → ${pred:.2f}")
    
    return model


def demo_model_persistence():
    """Demo 4: Model saving and loading (both single and multi-feature)"""
    print("\n🎯 Demo 4: Model Persistence")
    print("=" * 50)
    
    # Test with multi-feature model first
    print("Training a multi-feature model...")
    
    # Use actual CSV data if available
    csv_file = "data/sample_data.csv"
    if os.path.exists(csv_file):
        model = RentPredictionModel()
        model._load_from_csv(csv_file)
        model.train_model()
        
        if model.use_multi_features:
            print(f"Multi-feature model - {model.model.n_features} features")
            print(f"Intercept: {model.model.intercept:.4f}")
            
            # Save the multi-feature model
            print("\nSaving multi-feature model...")
            try:
                model.model.save_model("demo_multi_model.pkl")
                model.model.save_model("demo_multi_model.json", format='json')
                print("✅ Multi-feature model saved in both formats")
                
                # Load the model
                print("\nLoading multi-feature model...")
                new_model = LinearRegression()
                new_model.load_model("demo_multi_model.pkl")
                print(f"✅ Multi-feature model loaded successfully!")
                
            except Exception as e:
                print(f"❌ Multi-feature model persistence failed: {e}")
        else:
            print("CSV contains single-feature data, testing single-feature persistence...")
    
    # Also test single-feature model for backward compatibility
    print("\nTesting single-feature model persistence...")
    single_model = RentPredictionModel()
    single_model._load_default_data()
    single_model.train_model()
    
    original_coef = single_model.model.coefficients
    original_intercept = single_model.model.intercept
    
    print(f"Original single-feature model - Coef: {original_coef:.4f}, Intercept: {original_intercept:.4f}")
    
    # Save the single-feature model
    try:
        single_model.model.save_model("demo_single_model.pkl")
        print("✅ Single-feature model saved")
        
        # Load the model
        new_single_model = LinearRegression()
        new_single_model.load_model("demo_single_model.pkl")
        print(f"✅ Single-feature model loaded")
        
        # Verify they match
        if (abs(original_coef - new_single_model.coefficients) < 0.0001 and 
            abs(original_intercept - new_single_model.intercept) < 0.0001):
            print("✅ Single-feature model persistence working correctly!")
        else:
            print("❌ Single-feature model parameters don't match after loading")
            
    except Exception as e:
        print(f"❌ Single-feature persistence failed: {e}")


def demo_professional_features():
    """Demo 5: Professional features (error handling, validation)"""
    print("\n🎯 Demo 5: Professional Features")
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
    
    # Test invalid multi-feature input
    print("\nTesting multi-feature validation...")
    
    # Train a multi-feature model for testing
    test_features = np.random.rand(10, 3)  # 3 features
    test_targets = np.random.rand(10)
    model.fit(test_features, test_targets)
    
    try:
        # Try to predict with wrong number of features
        model.predict_single([1, 2])  # Only 2 features instead of 3
        print("❌ Should have failed on wrong feature count")
    except:
        print("✅ Proper multi-feature validation")
    
    # Test data validation
    print("\nTesting data validation...")
    rent_model = RentPredictionModel()
    
    try:
        rent_model._load_from_csv("nonexistent.csv")
        print("❌ Should have failed on missing file")
    except ValueError as e:
        print(f"✅ Proper file validation: {e}")
    
    # Test model info for both single and multi-feature
    print("\nTesting model information...")
    
    # Single feature model
    single_model = RentPredictionModel()
    single_model._load_default_data()
    single_model.train_model()
    info = single_model.model.get_model_info()
    print(f"✅ Single-feature model info: {info['equation']}")
    
    # Multi-feature model
    if os.path.exists("data/sample_data.csv"):
        multi_model = RentPredictionModel()
        multi_model._load_from_csv("data/sample_data.csv")
        if multi_model.use_multi_features:
            multi_model.train_model()
            info = multi_model.model.get_model_info()
            print(f"✅ Multi-feature model has {info['n_features']} features")


def run_unit_tests():
    """Demo 6: Run unit tests"""
    print("\n🎯 Demo 6: Unit Tests")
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
    """Demo 7: Performance benchmarking"""
    print("\n🎯 Demo 7: Benchmarking vs sklearn")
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


def main():
    """Run comprehensive demo of all features"""
    print("🚀 ENHANCED LINEAR REGRESSION PROJECT - COMPREHENSIVE DEMO")
    print("📈 Showcasing Professional ML Implementation with Multi-Feature Support")
    print("🌟 SPECIAL FOCUS: Advanced Multi-Feature Capabilities")
    print("=" * 70)
    print()
    
    # Ask user for demo preference
    print("Choose demo mode:")
    print("1. 🎯 Multi-Feature Focus (Quick)")
    print("2. 📋 Complete Demo (All Features)")
    print("3. 🏃 Auto-run Complete Demo")
    
    try:
        choice = input("\nEnter choice (1-3, or press Enter for auto-run): ").strip()
        
        if choice == "1":
            run_multi_feature_focus()
        elif choice == "2":
            run_complete_demo()
        else:
            print("🏃 Running complete demo automatically...\n")
            run_complete_demo()
            
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Demo error: {e}")


def run_multi_feature_focus():
    """Quick demo focusing only on multi-feature capabilities"""
    print("\n🎯 MULTI-FEATURE FOCUSED DEMO")
    print("🔥" * 40)
    print("🚀 Showcasing Advanced Multi-Feature Linear Regression")
    print("🔥" * 40)
    
    demo_csv_loading()
    demo_multi_features()
    
    print("\n🎉 MULTI-FEATURE DEMO COMPLETE!")
    print("=" * 50)
    print("✅ Multi-feature CSV data loading demonstrated")
    print("✅ 5-feature regression model trained and analyzed")
    print("✅ Feature impact analysis shown")
    print("✅ Advanced prediction capabilities demonstrated")
    print("🚀 Ready for production multi-feature use cases!")


def run_complete_demo():
    """Run all demos"""
    try:
        # Run all demos
        demo_basic_functionality()
        
        print("\n" + "🔥" * 50)
        print("🎉 NOW ENTERING: MULTI-FEATURE TERRITORY! 🎉")
        print("🔥" * 50)
        
        demo_csv_loading()
        demo_multi_features()
        demo_model_persistence()
        demo_professional_features()
        run_unit_tests()
        run_benchmarks()
        
        # Summary
        print("\n🎉 ENHANCED DEMO COMPLETE!")
        print("=" * 70)
        print("✅ Basic linear regression implementation (backward compatible)")
        print("✅ Multi-feature linear regression capability")
        print("✅ Auto-detecting CSV data loading (2-column or 6-column)")
        print("✅ Enhanced model persistence for both single and multi-feature")
        print("✅ Professional error handling and validation")
        print("✅ Comprehensive unit testing")
        print("✅ Performance benchmarking vs sklearn")
        print("✅ Clean, documented, production-ready code")
        print("✅ Feature impact analysis and model interpretability")
        print()
        
        # Cleanup demo files
        cleanup_files = ["demo_model.pkl", "demo_model.json", "demo_multi_model.pkl", 
                        "demo_multi_model.json", "demo_single_model.pkl"]
        for file in cleanup_files:
            if os.path.exists(file):
                os.remove(file)
                print(f"🧹 Cleaned up {file}")
                
    except Exception as e:
        print(f"Demo error: {e}")


if __name__ == "__main__":
    main()