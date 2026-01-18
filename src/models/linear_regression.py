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
        self.coefficients = None
        self.intercept = None
    
    def predict_single(self, x):
        """Predict for a single value or array of values."""
        if self.coefficients is None or self.intercept is None:
            raise ValueError("Model not trained. Call fit() first.")
        return self.coefficients * x + self.intercept

    def predict(self, m, x, c):
        return m * x + c
    
    def mse(self, x, y, m, c):
        y_pred = self.predict(m, x, c)
        return np.mean((y - y_pred) ** 2)
    
    def compute_gradients(self, x, y, m, c):
        """Compute analytical gradients for slope and intercept."""
        n = len(x)
        y_pred = self.predict(m, x, c)
        
        # Gradient w.r.t slope (m)
        dm = (-2/n) * np.sum(x * (y - y_pred))
        # Gradient w.r.t intercept (c)
        dc = (-2/n) * np.sum(y - y_pred)
        
        return dm, dc
    
    def fit(self, x, y, m=0.0, c=0.0, learning_rate=0.01, n_iterations=1000):
        """Train the linear regression model using gradient descent."""
        costs = []  # Track cost history
        
        for i in range(n_iterations):
            # Compute gradients
            dm, dc = self.compute_gradients(x, y, m, c)
            
            # Update parameters
            m -= learning_rate * dm
            c -= learning_rate * dc
            
            # Track cost every 100 iterations
            if i % 100 == 0:
                cost = self.mse(x, y, m, c)
                costs.append(cost)
                print(f"Iteration {i}, Cost: {cost:.6f}")

        self.coefficients = m
        self.intercept = c
        
        print(f"Model trained with coefficient: {self.coefficients:.4f} and intercept: {self.intercept:.4f}")
        return costs
    
    def r_squared(self, x, y):
        """Calculate R-squared score for model evaluation."""
        if self.coefficients is None or self.intercept is None:
            raise ValueError("Model not trained. Call fit() first.")
            
        y_pred = self.predict_single(x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def save_model(self, filepath, format='pickle'):
        """Save trained model to file.
        
        Args:
            filepath (str): Path to save the model
            format (str): 'pickle' or 'json' format
        """
        if self.coefficients is None or self.intercept is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        model_data = {
            'coefficients': float(self.coefficients),
            'intercept': float(self.intercept),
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
            self.coefficients = float(model_data['coefficients'])
            self.intercept = float(model_data['intercept'])
            
            # Display info
            saved_at = model_data.get('saved_at', 'Unknown')
            print(f"Model loaded from {filepath}")
            print(f"Saved at: {saved_at}")
            print(f"Coefficient: {self.coefficients:.4f}, Intercept: {self.intercept:.4f}")
            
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
        
        return {
            'coefficients': self.coefficients,
            'intercept': self.intercept,
            'equation': f'y = {self.coefficients:.4f}x + {self.intercept:.4f}'
        }