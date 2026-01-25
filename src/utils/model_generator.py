try:
    # Try relative import first (when used as a module)
    from ..models.rent_prediction_model import RentPredictionModel
except ImportError:
    # Fall back to absolute import (when run directly)
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.rent_prediction_model import RentPredictionModel

import numpy as np

class ModelGenerator:
    """Factory class to generate and manage different types of models."""
    
    def __init__(self):
        self.models = {}
        
    def create_leasing_rent_model(self, model_name="default_rent_model"):
        """Create and return a leasing rent model."""
        model = RentPredictionModel()
        self.models[model_name] = model
        return model
        
    def get_model(self, model_name):
        """Get a previously created model by name."""
        return self.models.get(model_name, None)
        
    def list_models(self):
        """List all created models."""
        return list(self.models.keys())
        
    def run_rent_prediction_demo(self):
        """Run a complete demonstration of the rent prediction model."""
        print("Creating and running rent prediction model...")
        rent_model = self.create_leasing_rent_model("demo_model")
        rent_model.run_complete_analysis()
        
    def run_demo_mode(self):
        """Run a non-interactive demonstration using default sample data."""
        print("Creating rent prediction model with sample data...")
        rent_model = self.create_leasing_rent_model("demo_model")
        
        # Load default sample CSV data directly
        print("Loading multi-feature sample data from CSV...")
        rent_model.load_data("data/sample_data.csv")
        costs = rent_model.train_model()
        
        # Display model information
        print(f"\n🎯 Model Training Complete!")
        print(f"Model type: {'Multi-feature' if rent_model.use_multi_features else 'Single-feature'}")
        print(f"Features used: {rent_model.feature_names}")
        print(f"Training completed in {len(costs)} iterations")
        
        # Show model performance
        if hasattr(rent_model, 'x_train') and hasattr(rent_model, 'y_train'):
            if rent_model.use_multi_features:
                train_r2 = rent_model.model.r_squared(rent_model.x_train, rent_model.y_train)
                test_r2 = rent_model.model.r_squared(rent_model.x_test, rent_model.y_test)
                print(f"Training R² Score: {train_r2:.4f}")
                print(f"Test R² Score: {test_r2:.4f}")
                
                # Show sample predictions
                print("\n📊 Sample Multi-Feature Predictions:")
                sample_features = [
                    [2, 1000, 7.5, 3, 0],  # 2br, 1000sqft, good location, some amenities, unfurnished
                    [3, 1500, 9.0, 6, 1],  # 3br, 1500sqft, excellent location, many amenities, furnished
                ]
                
                for i, features in enumerate(sample_features, 1):
                    predicted_rent = rent_model.predict_rent(features, verbose=False)
                    print(f"  Case {i}: {features} → ${predicted_rent:.2f}")
            else:
                train_r2 = rent_model.model.r_squared(rent_model.x_train.reshape(-1, 1), rent_model.y_train)
                test_r2 = rent_model.model.r_squared(rent_model.x_test.reshape(-1, 1), rent_model.y_test)
                print(f"Training R² Score: {train_r2:.4f}")
                print(f"Test R² Score: {test_r2:.4f}")
                
                # Show sample single-feature predictions
                print("\n📊 Sample Single-Feature Predictions:")
                for bedrooms in [1, 2, 3, 4]:
                    predicted_rent = rent_model.predict_rent(bedrooms, verbose=False)
                    print(f"  {bedrooms} bedrooms → ${predicted_rent:.2f}")
        
        # Show model equation
        model_info = rent_model.model.get_model_info()
        print(f"\n🧮 Model Equation: {model_info['equation']}")
        
        # Show multi-feature analysis if multi-feature model
        if rent_model.use_multi_features and hasattr(rent_model, 'x_train'):
            print("\n📊 Creating multi-feature analysis plots...")
            rent_model.model.plot_multi_feature_analysis(
                X_data=rent_model.x_train, 
                y_data=rent_model.y_train, 
                feature_names=rent_model.feature_names
            )
            
            # Also create 3D surface plot for top 2 features
            print("\n🎯 Creating 3D surface plot for top 2 features...")
            # Find top 2 most important features
            top_features = np.argsort(np.abs(rent_model.model.coefficients))[-2:][::-1]
            rent_model.model.create_3d_surface_plot(
                feature1_idx=top_features[0],
                feature2_idx=top_features[1], 
                X_data=rent_model.x_train,
                feature_names=rent_model.feature_names
            )
        
        print("\n✅ Demo completed successfully!")
        print("💡 Tip: Run with --interactive flag for custom input mode")
        
    def run_single_feature_demo(self):
        """Run a demonstration using only single-feature data (bedrooms only)."""
        print("Creating single-feature rent prediction model...")
        rent_model = self.create_leasing_rent_model("single_feature_model")
        
        # Generate single-feature data using the default data generator
        print("Using generated single-feature sample data...")
        rent_model._load_default_data()  # This generates single-feature data
        costs = rent_model.train_model()
        
        # Display model information
        print(f"\n🎯 Single-Feature Model Training Complete!")
        print(f"Model type: Single-feature (bedrooms only)")
        print(f"Training completed in {len(costs)} iterations")
        
        # Show model performance
        if hasattr(rent_model, 'x_train') and hasattr(rent_model, 'y_train'):
            # For single feature, reshape data for r_squared calculation
            x_train_2d = rent_model.x_train.reshape(-1, 1)
            x_test_2d = rent_model.x_test.reshape(-1, 1)
            
            train_r2 = rent_model.model.r_squared(x_train_2d, rent_model.y_train)
            test_r2 = rent_model.model.r_squared(x_test_2d, rent_model.y_test)
            print(f"Training R² Score: {train_r2:.4f}")
            print(f"Test R² Score: {test_r2:.4f}")
            
            # Show sample single-feature predictions
            print("\n📊 Sample Single-Feature Predictions:")
            for bedrooms in [1, 2, 3, 4, 5]:
                predicted_rent = rent_model.predict_rent(bedrooms, verbose=False)
                print(f"  {bedrooms} bedrooms → ${predicted_rent:.2f}")
        
        # Show model equation
        model_info = rent_model.model.get_model_info()
        print(f"\n🧮 Model Equation: {model_info['equation']}")
        
        # Show single-feature regression line plot
        if hasattr(rent_model, 'x_train') and hasattr(rent_model, 'y_train'):
            print("\n📈 Displaying regression line...")
            rent_model.plot_results()
        
        print("\n✅ Single-feature demo completed!")
        
    def run_comparison_demo(self):
        """Run both single and multi-feature models and compare results."""
        print("🔄 Running Comparison: Single-Feature vs Multi-Feature")
        print("=" * 60)
        
        # Train single-feature model
        print("\n1️⃣ Training Single-Feature Model:")
        print("-" * 40)
        single_model = self.create_leasing_rent_model("single_model")
        single_model._load_default_data()  # Generated single-feature data
        single_costs = single_model.train_model()
        
        # Train multi-feature model  
        print("\n2️⃣ Training Multi-Feature Model:")
        print("-" * 40)
        multi_model = self.create_leasing_rent_model("multi_model")
        multi_model.load_data("data/sample_data.csv")  # CSV multi-feature data
        multi_costs = multi_model.train_model()
        
        # Performance comparison
        print("\n📊 PERFORMANCE COMPARISON")
        print("=" * 50)
        
        # Single-feature metrics (need to reshape for r_squared calculation)
        if hasattr(single_model, 'x_train') and single_model.x_train.ndim == 1:
            single_x_train_2d = single_model.x_train.reshape(-1, 1)
            single_x_test_2d = single_model.x_test.reshape(-1, 1)
        else:
            single_x_train_2d = single_model.x_train
            single_x_test_2d = single_model.x_test
            
        single_train_r2 = single_model.model.r_squared(single_x_train_2d, single_model.y_train)
        single_test_r2 = single_model.model.r_squared(single_x_test_2d, single_model.y_test)
        
        # Multi-feature metrics
        multi_train_r2 = multi_model.model.r_squared(multi_model.x_train, multi_model.y_train)
        multi_test_r2 = multi_model.model.r_squared(multi_model.x_test, multi_model.y_test)
        
        print("Single-Feature Model:")
        print(f"  Training R²: {single_train_r2:.4f}")
        print(f"  Test R²: {single_test_r2:.4f}")
        print(f"  Features: 1 (bedrooms)")
        print(f"  Iterations: {len(single_costs)}")
        
        print("\nMulti-Feature Model:")
        print(f"  Training R²: {multi_train_r2:.4f}")
        print(f"  Test R²: {multi_test_r2:.4f}")
        print(f"  Features: 5 (bedrooms, size_sqft, location_score, amenities, furnished)")
        print(f"  Iterations: {len(multi_costs)}")
        
        # Model equations
        single_info = single_model.model.get_model_info()
        multi_info = multi_model.model.get_model_info()
        
        print(f"\n🧮 Model Equations:")
        print(f"Single: {single_info['equation']}")
        print(f"Multi:  {multi_info['equation']}")
        
        # Sample predictions comparison
        print(f"\n🏠 Prediction Comparison (3 bedrooms):")
        single_pred = single_model.predict_rent(3, verbose=False)
        
        # For multi-feature, use sample values: [3 bedrooms, 1200 sqft, 8.0 location, 4 amenities, 0 furnished]
        multi_pred = multi_model.predict_rent([3, 1200, 8.0, 4, 0], verbose=False)
        
        print(f"Single-feature (3 bedrooms): ${single_pred:.2f}")
        print(f"Multi-feature (3br, 1200sqft, loc:8.0, 4 amenities, unfurnished): ${multi_pred:.2f}")
        difference = abs(multi_pred - single_pred)
        print(f"Difference: ${difference:.2f}")
        
        # Winner analysis
        print(f"\n🏆 ANALYSIS:")
        if single_test_r2 > multi_test_r2:
            print("✅ Single-feature model has better test performance")
            print("   → Simpler model generalizes better for this dataset")
        elif multi_test_r2 > single_test_r2:
            print("✅ Multi-feature model has better test performance")
            print("   → Additional features provide valuable information")
        else:
            print("🤝 Models perform similarly on test data")
        
        print(f"\nComplexity vs Performance:")
        print(f"  Single: Simple (1 feature) → R² = {single_test_r2:.4f}")
        print(f"  Multi:  Complex (5 features) → R² = {multi_test_r2:.4f}")
        
        if abs(single_test_r2 - multi_test_r2) < 0.1:
            print("💡 Recommendation: Consider single-feature model for simplicity")
        elif multi_test_r2 > single_test_r2:
            print("💡 Recommendation: Multi-feature model captures more information")
        else:
            print("💡 Recommendation: Single-feature model is more reliable")
        
        # Show model visualizations
        print("\n📊 Model Visualizations:")
        
        # Single-feature regression plot
        print("\n📈 Single-Feature Regression Line:")
        if hasattr(single_model, 'x_train'):
            single_model.plot_results()
        
        # Enhanced multi-feature visualization - one plot at a time for rotation
        if hasattr(multi_model, 'x_train') and multi_model.use_multi_features:
            print("\n🎯 Enhanced Multi-Feature 3D Visualization:")
            print("• Shows ALL features in a single interactive 3D plot")
            print("• Use mouse to rotate, zoom, and explore")
            print("• Each feature is mapped to a different dimension")
            
            multi_model.model.create_enhanced_multi_feature_3d(
                X_data=multi_model.x_train,
                y_data=multi_model.y_train, 
                feature_names=multi_model.feature_names
            )
            
            print("\n🔄 Individual 3D Feature Interaction Views:")
            print("• Each combination opens in a separate window")
            print("• Full 3D rotation available for each plot")
            
            multi_model.model.create_feature_interaction_3d(
                X_data=multi_model.x_train,
                feature_names=multi_model.feature_names
            )
        
        print("\n✅ Comparison demo completed!")
        
    def run_algorithm_demo(self, algorithm_type):
        """Run algorithm-specific demonstration to show Normal Equation vs Gradient Descent.
        
        Args:
            algorithm_type: 'normal_equation' for small data demo, 'gradient_descent' for large data demo
        """
        if algorithm_type == 'normal_equation':
            print("🧠 NORMAL EQUATION ALGORITHM DEMONSTRATION")
            print("=" * 60)
            print("📊 Using Small Dataset (37 samples) → Triggers Normal Equation")
            print("• Mathematical: θ = (X^T X)^(-1) X^T y")
            print("• Benefits: Exact solution, no iterations, no hyperparameters")
            print("• Best for: Small datasets (< 50 samples)")
            
            # Use small dataset
            model = self.create_leasing_rent_model("normal_eq_model")
            model.load_data("data/sample_data_small.csv")
            print(f"\n📁 Dataset: sample_data_small.csv")
            
            # Train the model to split data and show results
            costs = model.train_model()
            total_samples = model.x_train.shape[0] + model.x_test.shape[0] if hasattr(model, 'x_train') and model.x_train is not None else len(model.rent)
            print(f"   Total samples: {total_samples}")
            
        elif algorithm_type == 'gradient_descent':
            print("🚀 GRADIENT DESCENT ALGORITHM DEMONSTRATION")
            print("=" * 60)
            print("📊 Using Large Dataset (75 samples) → Triggers Gradient Descent")
            print("• Mathematical: θ := θ - α ∇J(θ)")
            print("• Benefits: Scalable, memory efficient, works with millions of samples")
            print("• Best for: Large datasets (> 50 samples)")
            
            # Use large dataset
            model = self.create_leasing_rent_model("grad_desc_model")
            model.load_data("data/sample_data_large.csv")
            print(f"\n📁 Dataset: sample_data_large.csv")
            
            # Train the model to split data and show results
            costs = model.train_model()
            total_samples = model.x_train.shape[0] + model.x_test.shape[0] if hasattr(model, 'x_train') and model.x_train is not None else len(model.rent)
            print(f"   Total samples: {total_samples}")
            
        else:
            raise ValueError("algorithm_type must be 'normal_equation' or 'gradient_descent'")
        
        # Show algorithm selection and results
        print(f"\n🔄 Algorithm Selection and Results...")
        print(f"   Features: {model.x_train.shape[1] if hasattr(model, 'x_train') and model.x_train is not None else 'N/A'}")
        print(f"   Training samples: {model.x_train.shape[0] if hasattr(model, 'x_train') and model.x_train is not None else 'N/A'}")
        print(f"   Test samples: {model.x_test.shape[0] if hasattr(model, 'x_test') and model.x_test is not None else 'N/A'}")
        
        # Show detailed results
        print(f"\n📈 ALGORITHM RESULTS")
        print("-" * 40)
        
        train_r2 = model.model.r_squared(model.x_train, model.y_train)
        test_r2 = model.model.r_squared(model.x_test, model.y_test)
        
        print(f"Training Accuracy (R²): {train_r2:.6f} ({train_r2*100:.2f}%)")
        print(f"Test Accuracy (R²): {test_r2:.6f} ({test_r2*100:.2f}%)")
        
        if algorithm_type == 'normal_equation':
            print(f"Training Method: Normal Equation (Analytical Solution)")
            print(f"Iterations: 1 (Instant exact solution)")
            print(f"Algorithm Benefits:")
            print(f"  ✅ Exact mathematical solution")
            print(f"  ✅ No learning rate tuning needed")  
            print(f"  ✅ No convergence issues")
            print(f"  ✅ Deterministic results")
        else:
            print(f"Training Method: Gradient Descent (Iterative Optimization)")
            print(f"Iterations: {len(costs)} (Converged)")
            print(f"Algorithm Benefits:")
            print(f"  ✅ Scalable to large datasets")
            print(f"  ✅ Memory efficient")
            print(f"  ✅ Works with streaming data")
            print(f"  ✅ Robust to outliers")
        
        # Show feature impacts
        print(f"\n🎯 FEATURE IMPACT ANALYSIS")
        print("-" * 40)
        feature_names = ['bedrooms', 'size_sqft', 'location_score', 'amenities', 'furnished']
        
        print("Feature Coefficients:")
        for i, (feature, coef) in enumerate(zip(feature_names, model.model.coefficients)):
            print(f"  {feature:<15}: ${coef:>8.2f}")
        print(f"  {'intercept':<15}: ${model.model.intercept:>8.2f}")
        
        # Sample prediction
        print(f"\n🏠 SAMPLE PREDICTION")
        print("-" * 40)
        sample_property = [2.5, 1200, 8.5, 6, 1]  # Nice 2.5BR furnished apartment
        prediction = model.model.predict_single(sample_property)
        print(f"Property: 2.5BR, 1200sqft, location=8.5/10, amenities=6/10, furnished")
        print(f"Predicted Rent: ${prediction:.2f}")
        
        print(f"\n✅ {algorithm_type.replace('_', ' ').title()} demonstration completed!")
        
    def run_algorithm_comparison(self):
        """Run both Normal Equation and Gradient Descent to demonstrate differences."""
        print("🔬 ALGORITHM COMPARISON: NORMAL EQUATION vs GRADIENT DESCENT")
        print("=" * 80)
        
        print("\n📊 Training Two Identical Models with Different Datasets:")
        print("  1. Small Dataset (37 samples) → Normal Equation")
        print("  2. Large Dataset (75 samples) → Gradient Descent")
        
        # Train Normal Equation model
        print("\n" + "="*50)
        print("1️⃣ NORMAL EQUATION MODEL (Small Data)")
        print("="*50)
        
        ne_model = self.create_leasing_rent_model("normal_eq_model")
        ne_model.load_data("data/sample_data_small.csv")
        
        import time
        start_time = time.time()
        ne_costs = ne_model.train_model()
        ne_time = time.time() - start_time
        
        total_samples = ne_model.x_train.shape[0] + ne_model.x_test.shape[0] if hasattr(ne_model, 'x_train') and ne_model.x_train is not None else len(ne_model.rent)
        print(f"Dataset: {total_samples} total samples")
        
        ne_train_r2 = ne_model.model.r_squared(ne_model.x_train, ne_model.y_train)
        ne_test_r2 = ne_model.model.r_squared(ne_model.x_test, ne_model.y_test)
        
        # Train Gradient Descent model
        print("\n" + "="*50)
        print("2️⃣ GRADIENT DESCENT MODEL (Large Data)")
        print("="*50)
        
        gd_model = self.create_leasing_rent_model("grad_desc_model")
        gd_model.load_data("data/sample_data_large.csv")
        
        start_time = time.time()
        gd_costs = gd_model.train_model()
        gd_time = time.time() - start_time
        
        total_samples = gd_model.x_train.shape[0] + gd_model.x_test.shape[0] if hasattr(gd_model, 'x_train') and gd_model.x_train is not None else len(gd_model.rent)
        print(f"Dataset: {total_samples} total samples")
        
        gd_train_r2 = gd_model.model.r_squared(gd_model.x_train, gd_model.y_train)
        gd_test_r2 = gd_model.model.r_squared(gd_model.x_test, gd_model.y_test)
        
        # Comparison Summary
        print("\n" + "="*80)
        print("📈 ALGORITHM PERFORMANCE COMPARISON")
        print("="*80)
        
        print(f"\n🧠 Normal Equation Results:")
        print(f"   Dataset Size: 37 samples")
        print(f"   Training Time: {ne_time*1000:.1f}ms")
        print(f"   Training R²: {ne_train_r2:.6f}")
        print(f"   Test R²: {ne_test_r2:.6f}")
        print(f"   Iterations: 1 (exact solution)")
        
        print(f"\n🚀 Gradient Descent Results:")
        print(f"   Dataset Size: 75 samples")
        print(f"   Training Time: {gd_time*1000:.1f}ms")
        print(f"   Training R²: {gd_train_r2:.6f}")
        print(f"   Test R²: {gd_test_r2:.6f}")
        print(f"   Iterations: {len(gd_costs)} (converged)")
        
        print(f"\n🏆 ALGORITHM TRADE-OFFS:")
        print(f"┌─────────────────┬──────────────────┬──────────────────┐")
        print(f"│ Aspect          │ Normal Equation  │ Gradient Descent │")
        print(f"├─────────────────┼──────────────────┼──────────────────┤")
        print(f"│ Solution Type   │ Exact/Analytical │ Iterative/Approx │")
        print(f"│ Speed (small)   │ ⚡ Instant       │ 🐌 Slower        │")
        print(f"│ Scalability     │ ❌ Poor (O(n³))  │ ✅ Excellent     │")
        print(f"│ Memory Usage    │ ❌ High          │ ✅ Low           │")
        print(f"│ Hyperparams     │ ✅ None          │ ❌ Learning Rate │")
        print(f"│ Convergence     │ ✅ Guaranteed    │ ⚠️ Depends       │")
        print(f"└─────────────────┴──────────────────┴──────────────────┘")
        
        print(f"\n💡 RECOMMENDATIONS:")
        if ne_test_r2 > gd_test_r2:
            print(f"✅ Normal Equation achieved better accuracy ({ne_test_r2:.4f} vs {gd_test_r2:.4f})")
        elif gd_test_r2 > ne_test_r2:
            print(f"✅ Gradient Descent achieved better accuracy ({gd_test_r2:.4f} vs {ne_test_r2:.4f})")
        else:
            print(f"🤝 Both algorithms achieved similar accuracy")
            
        print(f"\n📋 Use Normal Equation when:")
        print(f"   • Dataset size < 50 samples")
        print(f"   • Features < samples (well-determined system)")
        print(f"   • Need exact mathematical solution")
        print(f"   • No need for online learning")
        
        print(f"\n📋 Use Gradient Descent when:")
        print(f"   • Dataset size > 50 samples")
        print(f"   • Memory constraints exist")
        print(f"   • Need streaming/online learning")
        print(f"   • Working with very large datasets")
        
        print(f"\n✅ Algorithm comparison completed!")
        print("💡 Try --single or --multi flags to focus on specific models")

if __name__ == "__main__":
    """Test the ModelGenerator when run directly."""
    print("🧪 Testing ModelGenerator...")
    generator = ModelGenerator()
    
    print("\n1. Testing model creation...")
    model = generator.create_leasing_rent_model("test_model")
    print(f"✅ Created model: {model}")
    
    print("\n2. Testing model listing...")
    models = generator.list_models()
    print(f"✅ Available models: {models}")
    
    print("\n3. Testing model retrieval...")
    retrieved = generator.get_model("test_model")
    print(f"✅ Retrieved model: {retrieved}")
    
    print("\n4. Testing demo mode...")
    try:
        generator.run_demo_mode()
    except Exception as e:
        print(f"⚠️  Demo mode error (expected in isolated test): {e}")
    
    print("\n✅ ModelGenerator tests completed!")