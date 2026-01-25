import numpy as np
import pickle
import json
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

class LinearRegression:

    def __init__(self):
        self.coefficients = None  # Will be scalar (1D) or array (multi-D)
        self.intercept = None
        self.n_features = None    # Track number of features
    
    def predict_single(self, X):
        """Predict for single or multiple features automatically.
        
        Args:
            X: Input features. Can be:
               - Scalar or 1D array for single feature
               - 1D array for multiple features (single sample)
               - 2D array for multiple samples with multiple features
        """
        if self.coefficients is None or self.intercept is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X = np.asarray(X)
        
        # Handle different input dimensions
        if self.n_features == 1:
            # Single feature model - backward compatibility
            if X.ndim == 0 or (X.ndim == 1 and len(X) == 1):
                # Single value prediction
                return float(self.coefficients * X + self.intercept)
            else:
                # Multiple values for single feature
                return self.coefficients * X + self.intercept
        else:
            # Multiple feature model - coefficients are already in original scale
            if X.ndim == 1:
                # Single sample with multiple features
                return np.dot(X, self.coefficients) + self.intercept
            else:
                # Multiple samples with multiple features
                return np.dot(X, self.coefficients) + self.intercept

    def predict(self, coefficients, X, intercept):
        """Internal prediction method that handles both single and multiple features."""
        X = np.asarray(X)
        coefficients = np.asarray(coefficients)
        
        if coefficients.ndim == 0:  # Single feature
            return coefficients * X + intercept
        else:  # Multiple features
            return np.dot(X, coefficients) + intercept
    
    def mse(self, X, y, coefficients, intercept):
        """Calculate mean squared error for given parameters."""
        y_pred = self.predict(coefficients, X, intercept)
        return np.mean((y - y_pred) ** 2)
    
    def compute_gradients(self, X, y, coefficients, intercept):
        """Compute analytical gradients for coefficients and intercept.
        
        Args:
            X: Feature matrix (n_samples, n_features) or vector for single feature
            y: Target values
            coefficients: Current coefficient values
            intercept: Current intercept value
        """
        X = np.asarray(X)
        y = np.asarray(y)
        coefficients = np.asarray(coefficients)
        
        n = len(y)
        y_pred = self.predict(coefficients, X, intercept)
        error = y - y_pred
        
        if X.ndim == 1:  # Single feature
            # Gradient w.r.t coefficient
            d_coeff = (-2/n) * np.sum(X * error)
            # Gradient w.r.t intercept
            d_intercept = (-2/n) * np.sum(error)
        else:  # Multiple features
            # Gradient w.r.t coefficients (vector)
            d_coeff = (-2/n) * np.dot(X.T, error)
            # Gradient w.r.t intercept
            d_intercept = (-2/n) * np.sum(error)
        
        return d_coeff, d_intercept
    
    def fit(self, X, y, learning_rate=0.01, n_iterations=1000, initial_coefficients=None, initial_intercept=0.0, method='auto'):
        """Train the linear regression model using gradient descent or normal equation.
        
        Args:
            X: Feature matrix. Can be 1D array (single feature) or 2D array (multiple features)
            y: Target values
            learning_rate: Learning rate for gradient descent
            n_iterations: Number of training iterations
            initial_coefficients: Initial coefficient values (auto-initialized if None)
            initial_intercept: Initial intercept value
            method: 'auto', 'gradient_descent', or 'normal_equation'
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Store original data for later predictions
        self.X_mean = None
        self.X_std = None
        self.y_mean = np.mean(y)
        
        # Determine feature dimensions and handle scaling
        if X.ndim == 1:
            # Single feature case - keep as 1D for backward compatibility
            self.n_features = 1
            X_scaled = X
            coefficients = initial_coefficients if initial_coefficients is not None else 0.0
            
            # For single feature, always use gradient descent
            self._fit_gradient_descent(X_scaled, y, learning_rate, n_iterations, coefficients, initial_intercept)
            
        else:
            # Multiple features case
            self.n_features = X.shape[1]
            n_samples = X.shape[0]
            
            # Decide on method
            if method == 'auto':
                # Use normal equation for small, well-determined systems
                if n_samples >= self.n_features and n_samples <= 50:
                    method = 'normal_equation'
                else:
                    method = 'gradient_descent'
            
            if method == 'normal_equation' and n_samples >= self.n_features:
                print(f"Training model with {self.n_features} feature(s) using Normal Equation...")
                self._fit_normal_equation(X, y)
            else:
                print(f"Training model with {self.n_features} feature(s) using Gradient Descent...")
                # Apply feature scaling for gradient descent
                self.X_mean = np.mean(X, axis=0)
                self.X_std = np.std(X, axis=0)
                # Avoid division by zero for constant features
                self.X_std = np.where(self.X_std == 0, 1, self.X_std)
                X_scaled = (X - self.X_mean) / self.X_std
                
                if initial_coefficients is not None:
                    coefficients = np.asarray(initial_coefficients)
                    if len(coefficients) != self.n_features:
                        raise ValueError(f"initial_coefficients must have {self.n_features} elements")
                else:
                    # Initialize coefficients with small random values instead of zeros
                    coefficients = np.random.normal(0, 0.01, self.n_features)
                
                # Use better learning rate for multi-feature
                if learning_rate == 0.01:  # Default learning rate
                    learning_rate = 0.001  # More reasonable for multi-feature
                elif learning_rate == 0.00001:  # From RentPredictionModel
                    learning_rate = 0.001  # Override with better rate
                    
                self._fit_gradient_descent(X_scaled, y, learning_rate, n_iterations, coefficients, initial_intercept)
                
        return getattr(self, 'costs', [])

    def _fit_normal_equation(self, X, y):
        """Train using the normal equation (analytical solution)."""
        # Add bias term (intercept column)
        X_with_bias = np.column_stack([np.ones(len(X)), X])
        
        try:
            # Normal equation: θ = (X^T X)^(-1) X^T y
            theta = np.linalg.solve(X_with_bias.T @ X_with_bias, X_with_bias.T @ y)
            
            self.intercept = theta[0]
            self.coefficients = theta[1:]
            
            # Calculate R² for display
            y_pred = self.predict_single(X)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - self.y_mean) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 1.0
            
            print(f"Model trained using Normal Equation (analytical solution)")
            print(f"Final R² score: {r2:.4f}")
            for i, coeff in enumerate(self.coefficients):
                print(f"  Feature {i+1} coefficient: {coeff:.2f}")
            print(f"  Intercept: {self.intercept:.2f}")
            
        except np.linalg.LinAlgError:
            print("Normal equation failed (singular matrix), falling back to gradient descent...")
            # Fallback to gradient descent
            self.X_mean = np.mean(X, axis=0)
            self.X_std = np.std(X, axis=0)
            self.X_std = np.where(self.X_std == 0, 1, self.X_std)
            X_scaled = (X - self.X_mean) / self.X_std
            coefficients = np.random.normal(0, 0.01, self.n_features)
            learning_rate = 0.01 / (self.n_features * 10)
            self._fit_gradient_descent(X_scaled, y, learning_rate, 5000, coefficients, 0.0)

    def _fit_gradient_descent(self, X_scaled, y, learning_rate, n_iterations, coefficients, initial_intercept):
        """Train using gradient descent."""
        
        intercept = initial_intercept
        costs = []  # Track cost history
        prev_cost = float('inf')
        
        for i in range(n_iterations):
            # Compute gradients on scaled data
            d_coeff, d_intercept = self.compute_gradients(X_scaled, y, coefficients, intercept)
            
            # Update parameters
            coefficients -= learning_rate * d_coeff
            intercept -= learning_rate * d_intercept
            
            # Track cost every 100 iterations
            if i % 100 == 0:
                cost = self.mse(X_scaled, y, coefficients, intercept)
                costs.append(cost)
                if i % 500 == 0:  # Reduce printing frequency
                    print(f"Iteration {i}, Cost: {cost:.2f}")
                
                # Early stopping if cost becomes NaN, infinite, or starts increasing consistently
                if np.isnan(cost) or np.isinf(cost):
                    print(f"Warning: Cost became {cost} at iteration {i}. Stopping early.")
                    break
                    
                # If multi-feature and cost is increasing significantly, reduce learning rate
                if self.n_features > 1 and i > 0 and cost > prev_cost * 1.1:
                    learning_rate *= 0.5
                    print(f"Cost increasing, reducing learning rate to {learning_rate:.8f}")
                    if learning_rate < 1e-8:
                        print(f"Learning rate too small, stopping at iteration {i}")
                        break
                        
                prev_cost = cost

        # Store scaled coefficients temporarily
        scaled_coefficients = coefficients
        
        # Transform coefficients back to original scale for multi-feature case
        if self.n_features > 1 and self.X_mean is not None:
            # Transform coefficients back to original scale
            self.coefficients = scaled_coefficients / self.X_std
            # Transform intercept back to original scale
            self.intercept = intercept - np.sum((scaled_coefficients / self.X_std) * self.X_mean)
        else:
            self.coefficients = scaled_coefficients
            self.intercept = intercept
        
        # Display training results
        if self.n_features == 1:
            print(f"Model trained with coefficient: {self.coefficients:.2f} and intercept: {self.intercept:.2f}")
        else:
            print(f"Model trained with {self.n_features} coefficients and intercept: {self.intercept:.2f}")
            for i, coeff in enumerate(self.coefficients):
                print(f"  Feature {i+1} coefficient: {coeff:.2f}")
        
        self.costs = costs
    
    def r_squared(self, X, y):
        """Calculate R-squared score for model evaluation."""
        if self.coefficients is None or self.intercept is None:
            raise ValueError("Model not trained. Call fit() first.")
            
        y_pred = self.predict_single(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        # Avoid division by zero
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        
        return 1 - (ss_res / ss_tot)
    
    def save_model(self, filepath, format='pickle'):
        """Save trained model to file.
        
        Args:
            filepath (str): Path to save the model
            format (str): 'pickle' or 'json' format
        """
        if self.coefficients is None or self.intercept is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        # Handle both single and multiple coefficients
        if self.n_features == 1:
            coefficients_data = float(self.coefficients)
        else:
            coefficients_data = self.coefficients.tolist()
            
        model_data = {
            'coefficients': coefficients_data,
            'intercept': float(self.intercept),
            'n_features': int(self.n_features),
            'saved_at': datetime.now().isoformat(),
            'model_type': 'LinearRegression'
        }
        
        if format.lower() == 'pickle':
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
        elif format.lower() == 'json':
            with open(filepath, 'w') as f:
                json.dump(model_data, f, indent=2)
        else:
            raise ValueError("Format must be 'pickle' or 'json'")
        
        print(f"Model saved to {filepath} in {format} format")
    
    def load_model(self, filepath, format='auto'):
        """Load trained model from file.
        
        Args:
            filepath (str): Path to load the model from
            format (str): 'pickle', 'json', or 'auto' to detect
        """
        if format == 'auto':
            # Auto-detect format from file extension
            if filepath.endswith('.json'):
                format = 'json'
            elif filepath.endswith('.pkl') or filepath.endswith('.pickle'):
                format = 'pickle'
            else:
                raise ValueError("Cannot auto-detect format. Specify 'pickle' or 'json'")
        
        try:
            if format.lower() == 'pickle':
                with open(filepath, 'rb') as f:
                    model_data = pickle.load(f)
            elif format.lower() == 'json':
                with open(filepath, 'r') as f:
                    model_data = json.load(f)
            else:
                raise ValueError("Format must be 'pickle' or 'json'")
            
            # Validate model data
            if not isinstance(model_data, dict):
                raise ValueError("Invalid model file format")
            
            required_keys = ['coefficients', 'intercept']
            if not all(key in model_data for key in required_keys):
                raise ValueError("Model file missing required parameters")
            
            # Load parameters
            coeffs = model_data['coefficients']
            if isinstance(coeffs, list):
                # Multiple features
                self.coefficients = np.array(coeffs)
                self.n_features = len(coeffs)
            else:
                # Single feature (backward compatibility)
                self.coefficients = float(coeffs)
                self.n_features = 1
                
            self.intercept = float(model_data['intercept'])
            
            # Load n_features if available (for newer saved models)
            if 'n_features' in model_data:
                self.n_features = int(model_data['n_features'])
            
            # Display info
            saved_at = model_data.get('saved_at', 'Unknown')
            print(f"Model loaded from {filepath}")
            print(f"Saved at: {saved_at}")
            if self.n_features == 1:
                print(f"Coefficient: {self.coefficients:.4f}, Intercept: {self.intercept:.4f}")
            else:
                print(f"Features: {self.n_features}, Intercept: {self.intercept:.4f}")
                for i, coeff in enumerate(self.coefficients):
                    print(f"  Feature {i+1} coefficient: {coeff:.4f}")
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Model file not found: {filepath}")
        except Exception as e:
            raise ValueError(f"Error loading model: {e}")
    
    def plot_training_progress(self, costs):
        """Plot cost reduction during training.
        
        Args:
            costs (list): List of cost values from training iterations
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot generate training progress plot.")
            return
            
        if not costs:
            print("No cost data provided for plotting.")
            return
        
        # Create iteration numbers (costs are recorded every 100 iterations)
        iterations = [i * 100 for i in range(len(costs))]
        
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, costs, 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Iteration')
        plt.ylabel('Cost (MSE)')
        plt.title('Training Progress: Cost vs Iterations')
        plt.grid(True, alpha=0.3)
        
        # Add some analysis text
        cost_reduction = costs[0] - costs[-1]
        cost_reduction_pct = (cost_reduction / costs[0]) * 100 if costs[0] > 0 else 0
        
        info_text = f'Initial Cost: {costs[0]:.6f}\nFinal Cost: {costs[-1]:.6f}\nReduction: {cost_reduction:.6f} ({cost_reduction_pct:.1f}%)'
        
        plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                verticalalignment='top', fontsize=9)
        
        plt.tight_layout()
        plt.show()
        
        # Print convergence analysis
        if len(costs) > 1:
            recent_change = abs(costs[-1] - costs[-2]) if len(costs) > 1 else 0
            if recent_change < 0.000001:
                print("✅ Model has converged (cost change < 0.000001)")
            elif cost_reduction_pct > 90:
                print("✅ Excellent convergence (>90% cost reduction)")
            elif cost_reduction_pct > 50:
                print("✅ Good convergence (>50% cost reduction)")
            else:
                print("⚠️ Limited convergence - consider more iterations or different learning rate")
    
    def get_model_info(self):
        """Get information about the current model."""
        if self.coefficients is None or self.intercept is None:
            return "Model not trained"
        
        if self.n_features == 1:
            # Single feature model
            equation = f'y = {self.coefficients:.4f}x + {self.intercept:.4f}'
        else:
            # Multiple feature model
            terms = []
            for i, coeff in enumerate(self.coefficients):
                terms.append(f'{coeff:.4f}x{i+1}')
            equation = f'y = {" + ".join(terms)} + {self.intercept:.4f}'
        
        return {
            'coefficients': self.coefficients,
            'intercept': self.intercept,
            'n_features': self.n_features,
            'equation': equation
        }
    
    def plot_multi_feature_analysis(self, X_data=None, y_data=None, feature_names=None):
        """Create comprehensive visualizations for multi-feature linear regression.
        
        Args:
            X_data: Training data features (optional, for partial dependency plots)
            y_data: Training data targets (optional, for actual vs predicted)
            feature_names: Names of features for better labeling
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot generate plots.")
            return
            
        if self.coefficients is None or self.intercept is None:
            print("Model not trained. Cannot create visualizations.")
            return
            
        if self.n_features == 1:
            print("Use regular plotting methods for single-feature models.")
            return
            
        # Set default feature names if not provided
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(self.n_features)]
        elif len(feature_names) != self.n_features:
            print(f"Warning: Expected {self.n_features} feature names, got {len(feature_names)}")
            feature_names = feature_names[:self.n_features] + [f'Feature {i+1}' for i in range(len(feature_names), self.n_features)]
        
        # Create subplots
        fig = plt.figure(figsize=(15, 10))
        
        # 1. Feature Importance (Coefficients)
        plt.subplot(2, 3, 1)
        coeffs = np.abs(self.coefficients)  # Use absolute values for importance
        colors = ['red' if c < 0 else 'blue' for c in self.coefficients]
        bars = plt.bar(range(len(coeffs)), coeffs, color=colors, alpha=0.7)
        plt.xlabel('Features')
        plt.ylabel('|Coefficient| (Importance)')
        plt.title('Feature Importance\n(Blue=Positive, Red=Negative)')
        plt.xticks(range(len(feature_names)), feature_names, rotation=45)
        
        # Add coefficient values on bars
        for i, (bar, coeff) in enumerate(zip(bars, self.coefficients)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + max(coeffs)*0.01,
                    f'{coeff:.2f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Equation Visualization
        plt.subplot(2, 3, 2)
        plt.axis('off')
        equation_text = "Linear Regression Equation:\n\n"
        equation_text += f"y = {self.intercept:.2f}"
        for i, (coeff, name) in enumerate(zip(self.coefficients, feature_names)):
            sign = '+' if coeff >= 0 else ''
            equation_text += f"\n{sign}{coeff:.2f}×{name}"
        
        plt.text(0.1, 0.5, equation_text, fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle='round,pad=1', facecolor='lightgray', alpha=0.8))
        plt.title('Model Equation')
        
        # 3. Partial Dependency Plots (if data provided)
        if X_data is not None:
            # Show top 3 most important features
            top_features = np.argsort(np.abs(self.coefficients))[-3:][::-1]
            
            for idx, feature_idx in enumerate(top_features[:3]):
                plt.subplot(2, 3, 3 + idx)
                
                # Create range for this feature
                feature_values = X_data[:, feature_idx]
                x_range = np.linspace(feature_values.min(), feature_values.max(), 50)
                
                # Keep other features at their mean values
                X_mean = np.mean(X_data, axis=0)
                predictions = []
                
                for x_val in x_range:
                    X_temp = X_mean.copy()
                    X_temp[feature_idx] = x_val
                    pred = np.dot(X_temp, self.coefficients) + self.intercept
                    predictions.append(pred)
                
                plt.plot(x_range, predictions, 'b-', linewidth=2)
                plt.scatter(feature_values, y_data if y_data is not None else 
                           np.dot(X_data, self.coefficients) + self.intercept, 
                           alpha=0.5, s=20, color='red')
                plt.xlabel(feature_names[feature_idx])
                plt.ylabel('Predicted Rent')
                plt.title(f'Partial Dependency: {feature_names[feature_idx]}')
                plt.grid(True, alpha=0.3)
        
        # 4. Actual vs Predicted (if data provided)
        if X_data is not None and y_data is not None:
            plt.subplot(2, 3, 6)
            predictions = np.dot(X_data, self.coefficients) + self.intercept
            
            plt.scatter(y_data, predictions, alpha=0.6, color='blue', s=50)
            
            # Perfect prediction line
            min_val = min(y_data.min(), predictions.min())
            max_val = max(y_data.max(), predictions.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
            
            plt.xlabel('Actual Values')
            plt.ylabel('Predicted Values')
            plt.title('Actual vs Predicted')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Add R² score
            r2 = self.r_squared(X_data, y_data)
            plt.text(0.05, 0.95, f'R² = {r2:.3f}', transform=plt.gca().transAxes,
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        # Print summary
        print("\n📊 Multi-Feature Analysis Summary:")
        print("=" * 50)
        most_important = np.argmax(np.abs(self.coefficients))
        print(f"Most influential feature: {feature_names[most_important]} (coeff: {self.coefficients[most_important]:.4f})")
        
        positive_features = [feature_names[i] for i, c in enumerate(self.coefficients) if c > 0]
        negative_features = [feature_names[i] for i, c in enumerate(self.coefficients) if c < 0]
        
        if positive_features:
            print(f"Features that increase rent: {', '.join(positive_features)}")
        if negative_features:
            print(f"Features that decrease rent: {', '.join(negative_features)}")
            
        print(f"Intercept (base rent): ${self.intercept:.2f}")
    
    def create_3d_surface_plot(self, feature1_idx=0, feature2_idx=1, X_data=None, feature_names=None):
        """Create a 3D surface plot for two selected features.
        
        Args:
            feature1_idx: Index of first feature for x-axis
            feature2_idx: Index of second feature for y-axis  
            X_data: Training data for determining ranges
            feature_names: Names of features
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot generate 3D plot.")
            return
            
        if self.coefficients is None or self.intercept is None:
            print("Model not trained. Cannot create 3D plot.")
            return
            
        if self.n_features < 2:
            print("Need at least 2 features for 3D surface plot.")
            return
            
        # Import 3D plotting
        from mpl_toolkits.mplot3d import Axes3D
        
        # Set default feature names
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(self.n_features)]
            
        # Determine ranges
        if X_data is not None:
            x1_range = np.linspace(X_data[:, feature1_idx].min(), X_data[:, feature1_idx].max(), 30)
            x2_range = np.linspace(X_data[:, feature2_idx].min(), X_data[:, feature2_idx].max(), 30)
            # Use mean values for other features
            other_features_mean = np.mean(X_data, axis=0)
        else:
            # Use default ranges if no data provided
            x1_range = np.linspace(0, 10, 30)
            x2_range = np.linspace(0, 10, 30)
            other_features_mean = np.zeros(self.n_features)
        
        # Create meshgrid
        X1, X2 = np.meshgrid(x1_range, x2_range)
        
        # Calculate predictions for the surface
        Z = np.zeros_like(X1)
        for i in range(X1.shape[0]):
            for j in range(X1.shape[1]):
                # Create feature vector with varying x1, x2 and fixed other features
                features = other_features_mean.copy()
                features[feature1_idx] = X1[i, j]
                features[feature2_idx] = X2[i, j]
                Z[i, j] = np.dot(features, self.coefficients) + self.intercept
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot surface
        surface = ax.plot_surface(X1, X2, Z, cmap='viridis', alpha=0.8, edgecolor='none')
        
        # Add data points if available
        if X_data is not None:
            y_pred = np.dot(X_data, self.coefficients) + self.intercept
            ax.scatter(X_data[:, feature1_idx], X_data[:, feature2_idx], y_pred, 
                      color='red', s=50, alpha=0.8, label='Data Points')
        
        # Labels and title
        ax.set_xlabel(feature_names[feature1_idx])
        ax.set_ylabel(feature_names[feature2_idx])
        ax.set_zlabel('Predicted Rent')
        ax.set_title(f'3D Surface: {feature_names[feature1_idx]} vs {feature_names[feature2_idx]} vs Rent')
        
        # Add colorbar
        fig.colorbar(surface, ax=ax, shrink=0.5)
        
        if X_data is not None:
            ax.legend()
        
        plt.show()
        
        print(f"\n🎯 3D Surface shows relationship between:")
        print(f"   X-axis: {feature_names[feature1_idx]} (coefficient: {self.coefficients[feature1_idx]:.4f})")
        print(f"   Y-axis: {feature_names[feature2_idx]} (coefficient: {self.coefficients[feature2_idx]:.4f})")
        print(f"   Z-axis: Predicted Rent")
        print(f"   Other features fixed at mean values")
    
    def create_enhanced_multi_feature_3d(self, X_data, y_data=None, feature_names=None):
        """Create enhanced 3D plots showing all features using color and size mapping.
        Shows one plot at a time for better 3D rotation.
        
        Args:
            X_data: Training data features
            y_data: Training data targets (optional)
            feature_names: Names of features
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available. Cannot generate enhanced 3D plot.")
            return
            
        if self.coefficients is None or self.intercept is None:
            print("Model not trained. Cannot create enhanced 3D plot.")
            return
            
        if self.n_features < 3:
            print("Need at least 3 features for enhanced 3D plot.")
            return
            
        # Import 3D plotting
        from mpl_toolkits.mplot3d import Axes3D
        import matplotlib.cm as cm
        
        # Set default feature names
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(self.n_features)]
            
        # Find top 3 most important features for axes
        top_features = np.argsort(np.abs(self.coefficients))[-3:][::-1]
        
        # Enhanced 3D scatter plot with all features represented
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # Use top 3 features for X, Y, Z axes
        x = X_data[:, top_features[0]]
        y = X_data[:, top_features[1]] 
        z = X_data[:, top_features[2]]
        
        # Use 4th feature for color (if available)
        if self.n_features >= 4:
            color_feature_idx = np.argsort(np.abs(self.coefficients))[-4]
            colors = X_data[:, color_feature_idx]
            colors_normalized = (colors - colors.min()) / (colors.max() - colors.min())
        else:
            colors_normalized = np.zeros(len(x))
            color_feature_idx = None
            
        # Use 5th feature for size (if available)
        if self.n_features >= 5:
            size_feature_idx = np.argsort(np.abs(self.coefficients))[-5]
            sizes = X_data[:, size_feature_idx]
            sizes_normalized = 50 + 200 * (sizes - sizes.min()) / (sizes.max() - sizes.min())
        else:
            sizes_normalized = 100
            size_feature_idx = None
        
        # Create scatter plot
        scatter = ax.scatter(x, y, z, c=colors_normalized, s=sizes_normalized, 
                             cmap='viridis', alpha=0.8, edgecolors='black', linewidth=0.5)
        
        ax.set_xlabel(f'{feature_names[top_features[0]]}\n(Coef: {self.coefficients[top_features[0]]:.2f})', fontsize=12)
        ax.set_ylabel(f'{feature_names[top_features[1]]}\n(Coef: {self.coefficients[top_features[1]]:.2f})', fontsize=12)
        ax.set_zlabel(f'{feature_names[top_features[2]]}\n(Coef: {self.coefficients[top_features[2]]:.2f})', fontsize=12)
        ax.set_title('Enhanced 3D: All Features Represented\n(Rotate with mouse for better view)', fontsize=14, pad=20)
        
        # Add colorbar for 4th feature
        if color_feature_idx is not None:
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
            cbar.set_label(f'{feature_names[color_feature_idx]} (Color Mapping)', fontsize=11)
            
        # Add text legend for all features
        legend_text = "Feature Mapping:\n"
        legend_text += f"X-axis: {feature_names[top_features[0]]}\n"
        legend_text += f"Y-axis: {feature_names[top_features[1]]}\n"
        legend_text += f"Z-axis: {feature_names[top_features[2]]}\n"
        if color_feature_idx is not None:
            legend_text += f"Color: {feature_names[color_feature_idx]}\n"
        if size_feature_idx is not None:
            legend_text += f"Size: {feature_names[size_feature_idx]}"
        
        ax.text2D(0.02, 0.98, legend_text, transform=ax.transAxes, 
                  bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.9),
                  verticalalignment='top', fontsize=10)
        
        plt.tight_layout()
        plt.show()
        
        # Print comprehensive analysis
        print("\n🎯 ENHANCED 3D VISUALIZATION:")
        print("=" * 50)
        print("🔄 Interactive 3D Plot - You can:")
        print("   • Rotate: Click and drag to rotate the view")
        print("   • Zoom: Use mouse wheel or zoom controls")
        print("   • Pan: Right-click and drag to pan")
        
        print(f"\n📊 Feature Representation:")
        print(f"   • X-axis: {feature_names[top_features[0]]} (Coefficient: {self.coefficients[top_features[0]]:.4f})")
        print(f"   • Y-axis: {feature_names[top_features[1]]} (Coefficient: {self.coefficients[top_features[1]]:.4f})")  
        print(f"   • Z-axis: {feature_names[top_features[2]]} (Coefficient: {self.coefficients[top_features[2]]:.4f})")
        if color_feature_idx is not None:
            print(f"   • Color: {feature_names[color_feature_idx]} (Coefficient: {self.coefficients[color_feature_idx]:.4f})")
        if size_feature_idx is not None:
            print(f"   • Size: {feature_names[size_feature_idx]} (Coefficient: {self.coefficients[size_feature_idx]:.4f})")
        
        # Show feature rankings
        feature_importance = list(zip(feature_names, np.abs(self.coefficients)))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n🏆 Feature Importance Ranking:")
        for i, (name, importance) in enumerate(feature_importance, 1):
            print(f"   {i}. {name}: {importance:.4f}")
    
    def create_feature_interaction_3d(self, X_data, feature_names=None):
        """Create individual 3D plots showing different feature interactions.
        Each plot opens separately for better 3D rotation.
        
        Args:
            X_data: Training data features  
            feature_names: Names of features
        """
        if not HAS_MATPLOTLIB:
            print("Matplotlib not available.")
            return
            
        if self.coefficients is None:
            print("Model not trained.")
            return
            
        if self.n_features < 3:
            print("Need at least 3 features.")
            return
            
        from mpl_toolkits.mplot3d import Axes3D
        import itertools
        
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(self.n_features)]
            
        # Get top features for meaningful combinations
        coeffs_abs = np.abs(self.coefficients)
        top_features = np.argsort(coeffs_abs)[-min(5, self.n_features):][::-1]
        
        # Create combinations from top features
        important_combinations = []
        for combo in itertools.combinations(top_features, 3):
            important_combinations.append(combo)
            if len(important_combinations) >= 3:  # Limit to 3 combinations
                break
        
        # Create each plot individually
        for i, (f1, f2, f3) in enumerate(important_combinations):
            fig = plt.figure(figsize=(12, 9))
            ax = fig.add_subplot(111, projection='3d')
            
            # Create surface for these 3 features
            x_range = np.linspace(X_data[:, f1].min(), X_data[:, f1].max(), 20)
            y_range = np.linspace(X_data[:, f2].min(), X_data[:, f2].max(), 20)
            
            X_grid, Y_grid = np.meshgrid(x_range, y_range)
            Z_pred = np.zeros_like(X_grid)
            
            # Calculate predictions for the surface
            other_features_mean = np.mean(X_data, axis=0)
            
            for xi in range(X_grid.shape[0]):
                for yi in range(X_grid.shape[1]):
                    features = other_features_mean.copy()
                    features[f1] = X_grid[xi, yi]
                    features[f2] = Y_grid[xi, yi]
                    # f3 is fixed at mean for surface calculation
                    features[f3] = other_features_mean[f3]
                    Z_pred[xi, yi] = np.dot(features, self.coefficients) + self.intercept
            
            # Plot surface
            ax.plot_surface(X_grid, Y_grid, Z_pred, alpha=0.6, cmap='viridis')
            
            # Plot actual data points
            ax.scatter(X_data[:, f1], X_data[:, f2], X_data[:, f3], 
                      color='red', s=60, alpha=0.8, edgecolors='black')
            
            ax.set_xlabel(f'{feature_names[f1]}\n(Coef: {self.coefficients[f1]:.2f})', fontsize=12)
            ax.set_ylabel(f'{feature_names[f2]}\n(Coef: {self.coefficients[f2]:.2f})', fontsize=12)
            ax.set_zlabel(f'{feature_names[f3]}\n(Coef: {self.coefficients[f3]:.2f})', fontsize=12)
            ax.set_title(f'3D Feature Interaction {i+1}: {feature_names[f1]} × {feature_names[f2]} × {feature_names[f3]}\n(Rotate with mouse)', 
                        fontsize=14, pad=20)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n🎯 3D Plot {i+1}: {feature_names[f1]} × {feature_names[f2]} × {feature_names[f3]}")
            print(f"   • Surface shows rent prediction based on {feature_names[f1]} and {feature_names[f2]}")
            print(f"   • Red dots show actual data points in 3D space")
            print(f"   • {feature_names[f3]} is on Z-axis, other features fixed at mean")
        
        print(f"\n✅ Created {len(important_combinations)} individual 3D feature interaction plots!")
        print("Each plot opens separately for full 3D rotation and interaction.")