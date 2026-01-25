import numpy as np
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Plotting functionality will be disabled.")
from .linear_regression import LinearRegression

class RentPredictionModel:
    def __init__(self):
        self.model = None
        # For backward compatibility, keep single feature attributes
        self.bedrooms = None
        self.rent = None
        
        # New multi-feature attributes
        self.features = None  # Will store all feature data
        self.feature_names = ['bedrooms', 'size_sqft', 'location_score', 'amenities', 'furnished']
        self.use_multi_features = False  # Flag to determine single vs multi feature mode
        
        # Train/test split data
        self.x_train = None
        self.y_train = None
        self.x_test = None
        self.y_test = None
        self.test_size = 0.2  # 20% for testing, 80% for training
        
    def load_data(self, csv_file=None):
        """Load training data from CSV file, user input, or default sample."""
        if csv_file:
            try:
                self._load_from_csv(csv_file)
                return
            except Exception as e:
                print(f"Failed to load CSV file: {e}")
                print("Falling back to manual input...")
        
        try:
            print("Enter training data for rent prediction model:")
            print("Options:")
            print("1. Enter data manually")
            print("2. Load from CSV file")
            print("3. Use default sample data (single-feature: bedrooms only)")
            print("4. Use multi-feature CSV data (5 features)")
            
            choice = input("Choose option (1/2/3/4): ").strip()
            
            if choice == '2':
                csv_path = input("Enter CSV file path: ").strip()
                self._load_from_csv(csv_path)
            elif choice == '3':
                self._load_default_data()
            elif choice == '4':
                print("Loading multi-feature sample data...")
                self._load_from_csv('data/sample_data.csv')
            else:
                self._load_manual_input()
                
        except (ValueError, IndexError, KeyboardInterrupt) as e:
            print(f"Input error: {e}")
            print("Using multi-feature CSV data as fallback...")
            try:
                self._load_from_csv('data/sample_data.csv')
            except:
                print("CSV fallback failed. Using default single-feature data...")
                self._load_default_data()
    
    def _load_from_csv(self, csv_path):
        """Load data from CSV file. Auto-detects single feature (bedrooms, rent) or multi-feature format."""
        try:
            # First, try to read with pandas-like approach to handle headers
            with open(csv_path, 'r') as f:
                header = f.readline().strip().split(',')
            
            # Load data
            data = np.loadtxt(csv_path, delimiter=',', skiprows=1)  # Skip header
            
            if len(data) == 0:
                raise ValueError("CSV file is empty")
                
            # Determine format based on number of columns
            if data.shape[1] == 2:
                # Legacy format: bedrooms, rent
                self.use_multi_features = False
                self.bedrooms = data[:, 0]
                self.rent = data[:, 1]
                print(f"Loaded {len(self.bedrooms)} data points (single feature: bedrooms) from CSV")
                
            elif data.shape[1] == 6:
                # New multi-feature format: bedrooms, size_sqft, location_score, amenities, furnished, rent
                self.use_multi_features = True
                self.features = data[:, :-1]  # All columns except last (rent)
                self.rent = data[:, -1]       # Last column is rent
                
                # Also store bedrooms for backward compatibility
                self.bedrooms = data[:, 0]
                
                print(f"Loaded {len(self.rent)} data points (multi-feature) from CSV")
                print(f"Features: {', '.join(self.feature_names)}")
                
            else:
                raise ValueError(f"CSV must have 2 columns (bedrooms, rent) or 6 columns ({', '.join(self.feature_names)}, rent)")
            
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {e}")
    
    def train_test_split(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets.
        
        Args:
            test_size (float): Proportion of data for testing (default 0.2 = 20%)
            random_state (int): Random seed for reproducible splits
        """
        if self.rent is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        # Set random seed for reproducibility
        np.random.seed(random_state)
        
        # Create shuffled indices
        n_samples = len(self.rent)
        indices = np.random.permutation(n_samples)
        
        # Calculate split point
        test_samples = int(n_samples * test_size)
        train_samples = n_samples - test_samples
        
        # Split indices
        train_idx = indices[:train_samples]
        test_idx = indices[train_samples:]
        
        # Split data based on feature mode
        if self.use_multi_features:
            self.x_train = self.features[train_idx]
            self.x_test = self.features[test_idx]
            feature_desc = f"{self.features.shape[1]} features"
        else:
            self.x_train = self.bedrooms[train_idx]
            self.x_test = self.bedrooms[test_idx]
            feature_desc = "bedrooms"
        
        self.y_train = self.rent[train_idx]
        self.y_test = self.rent[test_idx]
        self.test_size = test_size
        
        print(f"Data split: {len(self.x_train)} training samples, {len(self.x_test)} test samples")
        print(f"Using {feature_desc} as input features")
    
    def _load_manual_input(self):
        """Load data from manual user input"""
        bedrooms_input = input("Enter number of bedrooms (comma-separated, e.g., 1,2,3,4): ")
        rent_input = input("Enter corresponding rent values (comma-separated): ")
        
        self.bedrooms = np.array([float(x.strip()) for x in bedrooms_input.split(",")])
        self.rent = np.array([float(x.strip()) for x in rent_input.split(",")])
        
        if len(self.bedrooms) != len(self.rent):
            raise ValueError("Number of bedroom values must match number of rent values")
        
        if len(self.bedrooms) == 0:
            raise ValueError("No data points provided")
            
        print(f"Loaded {len(self.bedrooms)} data points successfully!")
    
    def _load_default_data(self):
        """Load default sample data with more data points for meaningful train/test split"""
        # Generate more realistic dataset with some noise
        np.random.seed(42)  # For reproducible results
        bedrooms_base = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6]
        
        # Create multiple samples for each bedroom count
        bedrooms_list = []
        rent_list = []
        
        for bed in bedrooms_base:
            # Generate 3-4 samples per bedroom count
            samples = 4 if bed in [2, 3, 4] else 3
            for _ in range(samples):
                bedrooms_list.append(bed)
                # Base rent: ~400 per bedroom + 400 base + some noise
                base_rent = 400 * bed + 400
                noise = np.random.normal(0, 50)  # Add realistic noise
                rent_list.append(max(base_rent + noise, 500))  # Ensure minimum rent
        
        self.bedrooms = np.array(bedrooms_list)
        self.rent = np.array(rent_list)
        print(f"Generated realistic dataset with {len(self.bedrooms)} data points")
            
    def train_model(self, use_split=True):
        """Train the linear regression model.
        
        Args:
            use_split (bool): If True, use train/test split for evaluation
        """
        if self.rent is None:
            self.load_data()
        
        if use_split and (self.x_train is None or self.y_train is None):
            print("Performing train/test split...")
            self.train_test_split()
        
        self.model = LinearRegression()
        print("\nTraining model...")
        
        # Use training data if split is available, otherwise use all data
        if use_split and self.x_train is not None:
            training_x, training_y = self.x_train, self.y_train
            print(f"Training on {len(training_x)} samples...")
        else:
            if self.use_multi_features:
                training_x = self.features
            else:
                training_x = self.bedrooms
            training_y = self.rent
            print(f"Training on all {len(training_x)} samples...")
        
        # Adjust parameters for multi-feature models
        if self.use_multi_features:
            learning_rate = 0.001    # Better learning rate for multiple features
            n_iterations = 5000      # More iterations for convergence
        else:
            learning_rate = 0.01     # Original learning rate for single feature
            n_iterations = 1000
            
        costs = self.model.fit(training_x, training_y, 
                              learning_rate=learning_rate, 
                              n_iterations=n_iterations)
        
        # Evaluate model performance
        print(f"\nModel Performance:")
        
        # Training performance
        train_r2 = self.model.r_squared(training_x, training_y)
        print(f"Training R² Score: {train_r2:.4f}")
        
        # Test performance (if split was performed)
        if use_split and self.x_test is not None:
            test_r2 = self.model.r_squared(self.x_test, self.y_test)
            print(f"Test R² Score: {test_r2:.4f}")
            
            # Calculate test RMSE for more detailed evaluation
            test_predictions = self.model.predict_single(self.x_test)
            test_rmse = np.sqrt(np.mean((self.y_test - test_predictions) ** 2))
            print(f"Test RMSE: ${test_rmse:.2f}")
            
            # Check for overfitting
            if train_r2 - test_r2 > 0.1:
                print("⚠️  Warning: Possible overfitting detected (train R² >> test R²)")
            else:
                print("✅ Good generalization: Train and test performance are similar")
        
        return costs
        
    def predict_rent(self, features_input, verbose=True):
        """Predict rent for given features.
        
        Args:
            features_input: For single feature models - number of bedrooms (float)
                           For multi-feature models - list/array [bedrooms, size_sqft, location_score, amenities, furnished]
            verbose: Whether to print prediction results (default True)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_model() first.")
        
        # Handle input based on model type
        if self.use_multi_features:
            if isinstance(features_input, (int, float)):
                # If only bedrooms provided for multi-feature model, prompt for all features
                if verbose:
                    print("Multi-feature model requires all features:")
                    print("Please provide: [bedrooms, size_sqft, location_score, amenities, furnished]")
                return None
            
            features_input = np.array(features_input)
            if len(features_input) != 5:
                raise ValueError("Multi-feature model requires 5 features: bedrooms, size_sqft, location_score, amenities, furnished")
                
            prediction = self.model.predict_single(features_input)
            if verbose:
                print(f"Predicted rent for features {features_input}: ${prediction:.2f}")
            
        else:
            # Single feature model (backward compatibility)
            if isinstance(features_input, (list, np.ndarray)) and len(features_input) > 1:
                if verbose:
                    print("Single-feature model only uses bedrooms. Using first value.")
                features_input = features_input[0]
                
            prediction = self.model.predict_single(features_input)
            if verbose:
                print(f"Predicted rent for {features_input} bedroom(s): ${prediction:.2f}")
            
        return prediction
            
        return prediction
        
    def interactive_prediction(self):
        """Interactive prediction interface."""
        print("\n--- Rent Prediction ---")
        
        if self.use_multi_features:
            print("Multi-feature model requires:")
            print("1. Number of bedrooms")
            print("2. Size in square feet")
            print("3. Location score (1-10)")
            print("4. Number of amenities")
            print("5. Furnished (0=No, 1=Yes)")
            print()
            
        while True:
            try:
                if self.use_multi_features:
                    print("Enter features (comma-separated) or 'quit' to exit:")
                    user_input = input("bedrooms, sqft, location_score, amenities, furnished: ")
                    
                    if user_input.lower() == 'quit':
                        break
                        
                    features = [float(x.strip()) for x in user_input.split(',')]
                    if len(features) != 5:
                        print("Please provide exactly 5 values.")
                        continue
                        
                    self.predict_rent(features)
                    
                else:
                    # Single feature mode
                    bedrooms = input("Enter number of bedrooms (or 'quit' to exit): ")
                    if bedrooms.lower() == 'quit':
                        break
                        
                    bedrooms = float(bedrooms)
                    self.predict_rent(bedrooms)
                    
            except ValueError:
                print("Please enter valid numbers.")
            except KeyboardInterrupt:
                print("\nExiting...")
                break
                
    def plot_results(self, show_split=True):
        """Plot training data, test data, and regression line.
        
        Args:
            show_split (bool): If True and train/test split exists, color code the points
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot generate plots.")
            return
            
        if self.model is None or self.bedrooms is None:
            raise ValueError("Model not trained or data not loaded.")
            
        plt.figure(figsize=(12, 8))
        
        # Plot data points
        if show_split and self.x_train is not None and self.x_test is not None:
            # Plot training and test data with different colors
            plt.scatter(self.x_train, self.y_train, color='blue', label=f'Training Data (n={len(self.x_train)})', s=100, alpha=0.7)
            plt.scatter(self.x_test, self.y_test, color='red', label=f'Test Data (n={len(self.x_test)})', s=100, alpha=0.7)
        else:
            # Plot all data
            plt.scatter(self.bedrooms, self.rent, color='blue', label='Training Data', s=100)
        
        # Plot regression line
        x_line = np.linspace(min(self.bedrooms), max(self.bedrooms), 100)
        y_line = self.model.predict_single(x_line)
        plt.plot(x_line, y_line, color='green', label='Regression Line', linewidth=2)
        
        plt.xlabel('Number of Bedrooms')
        plt.ylabel('Rent ($)')
        plt.title('Rent Prediction Model - Training vs Test Data')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Calculate R² scores for model performance display
        if show_split and self.x_train is not None and self.x_test is not None:
            train_r2 = self.model.r_squared(self.x_train, self.y_train)
            test_r2 = self.model.r_squared(self.x_test, self.y_test)
            r2_text = f'Training R² = {train_r2:.4f}\nTest R² = {test_r2:.4f}'
            
            # Calculate performance metrics
            r2_gap = train_r2 - test_r2
            test_predictions = self.model.predict_single(self.x_test)
            rmse = np.sqrt(np.mean((self.y_test - test_predictions) ** 2))
            mae = np.mean(np.abs(self.y_test - test_predictions))
            
            # Note: These are heuristic thresholds for demonstration
            # In practice, use cross-validation and domain-specific metrics
            
            if test_r2 >= 0.9 and r2_gap <= 0.05:
                performance = "Excellent Model!"
                advice = "Ready for deployment"
            elif test_r2 >= 0.7 and r2_gap <= 0.1:
                performance = "Good Model"
                advice = "Consider more data for improvement"
            elif test_r2 >= 0.5 and r2_gap <= 0.15:
                performance = "Moderate Model"
                advice = "May need feature engineering"
            elif r2_gap > 0.15:
                performance = "Overfitting Detected!"
                advice = "Try regularization or more data"
            elif train_r2 < 0.5 and test_r2 < 0.5:
                performance = "Underfitting"
                advice = "Try more complex model or features"
            else:
                performance = "Needs Investigation"
                advice = "Review data quality and model assumptions"
            
            # Add practical metrics for rent prediction
            within_50 = np.mean(np.abs(self.y_test - test_predictions) <= 50)
            within_100 = np.mean(np.abs(self.y_test - test_predictions) <= 100)
            
            r2_text += f'\nRMSE: {rmse:.2f} USD | MAE: {mae:.2f} USD'
            r2_text += f'\nWithin 50 USD: {within_50:.1%} | Within 100 USD: {within_100:.1%}'
            r2_text += f'\n{performance}'
            r2_text += f'\n{advice}'
        else:
            # Use all data if no train/test split
            all_r2 = self.model.r_squared(self.bedrooms, self.rent)
            r2_text = f'R² Score = {all_r2:.4f}'
            
            if all_r2 >= 0.9:
                performance = "Excellent Model!"
            elif all_r2 >= 0.7:
                performance = "Good Model"
            elif all_r2 >= 0.5:
                performance = "Moderate Model"
            else:
                performance = "Poor Model"
            
            r2_text += f'\n{performance}'
        
        # Add model equation and R² scores to plot
        equation = f'Rent = {self.model.coefficients:.2f} × Bedrooms + {self.model.intercept:.2f} USD'
        info_text = f'{equation}\n\n{r2_text}'
        
        plt.text(0.05, 0.95, info_text, transform=plt.gca().transAxes, 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9),
                verticalalignment='top', fontsize=10)
        
        plt.show()
        
    def run_complete_analysis(self):
        """Run complete model training and analysis."""
        print("=== Advanced Rent Prediction Model ===")
        print("Supports both single-feature (bedrooms only) and multi-feature models\n")
        
        # Load data and train model
        self.load_data()
        costs = self.train_model()
        
        # Show model equation
        model_info = self.model.get_model_info()
        print(f"\nModel Equation: {model_info['equation']}")
        
        if self.use_multi_features:
            print("\nFeature Coefficients:")
            for i, (feature_name, coeff) in enumerate(zip(self.feature_names, self.model.coefficients)):
                print(f"  {feature_name}: {coeff:.4f}")
        
        # Interactive predictions
        self.interactive_prediction()
        
        # Plot results (simplified for multi-feature)
        if not self.use_multi_features:
            self.plot_results()
        else:
            print("\nNote: Plotting is simplified for multi-feature models.")
            print("Consider using dimensionality reduction techniques for visualization.")
        
        # Optionally save the model
        save_choice = input("\nSave trained model? (y/n): ").strip().lower()
        if save_choice == 'y':
            model_type = "multi" if self.use_multi_features else "single"
            filename = input(f"Enter filename (without extension) [default: rent_model_{model_type}]: ").strip() 
            filename = filename or f"rent_model_{model_type}"
            self.save_model(f"{filename}.pkl")
    
    def save_model(self, filepath):
        """Save the trained model to file."""
        if self.model is None:
            raise ValueError("No trained model to save")
        
        try:
            self.model.save_model(filepath)
            print(f"Model saved successfully to {filepath}")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def load_model(self, filepath):
        """Load a previously trained model from file."""
        try:
            self.model = LinearRegression()
            self.model.load_model(filepath)
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False