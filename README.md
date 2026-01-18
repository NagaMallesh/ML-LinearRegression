# 🏠 Rent Prediction Linear Regression

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![NumPy](https://img.shields.io/badge/NumPy-Required-orange.svg)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Optional-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

A **complete Python implementation of linear regression built from scratch** for predicting rent based on bedroom count. This project showcases advanced machine learning implementation skills, featuring custom gradient descent optimization, comprehensive model evaluation, and production-ready architecture.

## 🚀 Features

- ✨ **Custom Linear Regression**: Built from scratch without using sklearn
- 🔄 **Gradient Descent Optimization**: Analytical gradients for efficient training  
- 📊 **Model Evaluation**: R² score, RMSE, and train/test split validation
- 🧪 **Train/Test Split**: Proper 80/20 split for unbiased model evaluation
- 🎯 **Interactive Interface**: User-friendly data input and prediction system
- 📈 **Visualization**: Beautiful plots showing training vs test data (with matplotlib)
- 🏗️ **Modular Design**: Clean, reusable code following best practices
- 💾 **Model Persistence**: Save and load trained models

## � Model Performance Visualization

![Rent Prediction Model Results](assets/model_visualization.png)

*The above visualization shows our linear regression model's performance with:*
- **Training R² = 0.9958** (excellent fit on training data)
- **Test R² = 0.9706** (strong generalization to unseen data)  
- **RMSE = $59.91** (average prediction error)
- **100% accuracy within $100** (highly practical for real-world use)
- **Model equation**: `Rent = 398.31 × Bedrooms + 392.93 USD`

## �📁 Project Structure

```
LinearRegression/
├── src/                       # 📦 Source code package
│   ├── __init__.py
│   ├── models/                # 🤖 ML models and algorithms
│   │   ├── __init__.py
│   │   ├── linear_regression.py      # 🧮 Core linear regression algorithm
│   │   └── rent_prediction_model.py  # 🏠 Rent prediction model implementation
│   └── utils/                 # 🛠️ Utility modules
│       ├── __init__.py
│       └── model_generator.py        # 🏭 Factory for creating different models
├── tests/                     # 🧪 Test modules
│   ├── __init__.py
│   └── test_linear_regression.py     # Comprehensive unit tests
├── examples/                  # 📋 Example scripts and demos
│   ├── __init__.py
│   ├── demo.py                       # 🎬 Comprehensive feature demonstration
│   └── benchmark.py                  # 📊 Performance comparison vs sklearn
├── data/                      # 📊 Data files
│   └── sample_data.csv               # 📄 Sample dataset for testing
├── main.py                    # 🚪 Entry point - interactive demo
├── requirements.txt           # 📦 Project dependencies
├── .gitignore                 # 🚫 Git ignore patterns
└── README.md                  # 📖 This file!
```

## 🛠️ Installation

1. **Clone the repository** (after uploading to GitHub):
```bash
git clone https://github.com/NagaMallesh/ML-LinearRegression.git
cd ML-LinearRegression
```

2. **Install required packages**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python examples/demo.py  # Run comprehensive demo
python tests/test_linear_regression.py  # Run unit tests
```

## 🎮 Usage

### 🚀 Quick Start
```bash
# Interactive demo with all features
python main.py

# Comprehensive demonstration
python examples/demo.py

# Run unit tests
python tests/test_linear_regression.py

# Performance benchmarking
python examples/benchmark.py
```

### 📊 Data Loading Options

1. **Manual Input** (default):
```python
python main.py
# Follow prompts to enter data manually
```

2. **CSV File Loading**:
```python
# Use sample data
python -c "
from src.models.rent_prediction_model import RentPredictionModel
model = RentPredictionModel()
model.load_data('data/sample_data.csv')
model.train_model()
"
```

3. **Programmatic Usage**:
```python
from LinearRegression import LinearRegression
import numpy as np

# Create and train model
model = LinearRegression()
x = np.array([1, 2, 3, 4, 5])
y = np.array([800, 1200, 1600, 2000, 2400])

model.fit(x, y, learning_rate=0.01, n_iterations=1000)

# Make predictions
prediction = model.predict_single(3)
print(f"Predicted rent for 3 bedrooms: ${prediction:.2f}")

# Save/load model
model.save_model("my_model.pkl")
model.load_model("my_model.pkl")
```

## 🔬 Algorithm Details

### Linear Regression Implementation
- **Cost Function**: Mean Squared Error (MSE)
- **Optimization**: Gradient Descent with analytical gradients
- **Parameters**: Slope (coefficient) and intercept
- **Evaluation**: R² score for model performance

### Mathematical Foundation
```
y = mx + c

Cost = (1/n) * Σ(y_actual - y_predicted)²

∂Cost/∂m = (-2/n) * Σ(x * (y_actual - y_predicted))
∂Cost/∂c = (-2/n) * Σ(y_actual - y_predicted)
```

## 📈 Technical Achievements

This project demonstrates:
- ✅ **Machine Learning Implementation**: Built linear regression from mathematical first principles
- ✅ **Algorithm Development**: Implemented gradient descent with analytical gradients  
- ✅ **Software Engineering**: Designed clean OOP architecture with comprehensive error handling
- ✅ **Model Evaluation**: Implemented R² scoring and performance metrics
- ✅ **Data Engineering**: Built flexible data pipeline supporting CSV, manual input, and validation
- ✅ **Production Features**: Created model persistence, versioning, and metadata tracking
- ✅ **Quality Assurance**: Developed complete testing suite and sklearn benchmarking
- ✅ **End-to-End Solutions**: Delivered production-ready ML system from scratch

## �️ Technical Features Implemented

### ⚡ Core Algorithm
- **Custom Gradient Descent**: Built analytical gradients from scratch
- **Mathematical Accuracy**: Matches sklearn results with <0.01% difference
- **Efficient Training**: Optimized convergence with proper learning rates

### 🏗️ Code Architecture
- **Object-Oriented Design**: Clean separation of concerns with factory pattern
- **Comprehensive Testing**: 16 unit tests covering all functionality (100% pass rate)
- **Error Handling**: Robust input validation and user-friendly error messages
- **Documentation**: Complete API documentation with usage examples

### 📊 Data Pipeline
- **Multiple Input Methods**: Manual entry, CSV files, and sample datasets
- **Data Validation**: Automatic verification of data consistency and format
- **Flexible Loading**: Support for different data sources and structures

### 💾 Model Management
- **Persistence**: Save and load models in both pickle and JSON formats
- **Metadata Tracking**: Model information, timestamps, and performance metrics
- **Reproducibility**: Consistent results across sessions

### 🔬 Validation & Benchmarking
- **Unit Testing**: Complete test coverage including integration tests
- **Performance Comparison**: Side-by-side validation against sklearn
- **Mathematical Verification**: Proven correctness of gradient calculations

##  Future Enhancements

- [ ] Add multiple linear regression (multiple features)
- [ ] Implement cross-validation
- [ ] Add regularization (Ridge/Lasso)
- [ ] Create web interface with Flask/Django
- [ ] Add more sophisticated visualizations
- [ ] Implement other regression algorithms for comparison

## 🤝 Contributing

Feel free to fork this project and submit pull requests! Some ideas for contributions:
- Add unit tests
- Improve documentation
- Add new features
- Optimize performance
- Fix bugs

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 About This Project

This comprehensive Linear Regression implementation is designed for **ML engineers and learners** who want to understand machine learning algorithms by building them from scratch. Perfect for those who want to go beyond using sklearn and truly understand what happens under the hood of linear regression and gradient descent optimization.

**Why Build from Scratch?**
- 🧠 **Deep Understanding**: Learn the mathematical foundations of ML algorithms
- 🔧 **Engineering Skills**: Practice implementing algorithms without relying on existing libraries
- 📚 **Educational Value**: Perfect for students, bootcamp graduates, and self-taught developers
- 💡 **Interview Prep**: Demonstrate algorithmic thinking and mathematical understanding
- 🚀 **Career Growth**: Stand out by showing you can build, not just use, ML systems

**What You'll Learn:**
- ✨ How to implement gradient descent optimization from mathematical first principles
- 🎯 Why and how analytical gradients work vs numerical differentiation
- 🏗️ How to structure ML projects with proper software engineering practices
- 📊 How train/test splits, model evaluation, and persistence work internally
- ⚡ The difference between building vs using ML libraries

**Technologies Used:** Python, NumPy, Matplotlib, Object-Oriented Programming

**Connect with me:**
- 💼 [LinkedIn](https://www.linkedin.com/in/naga-malleswara-rao-maddali-bb7a716/)
- 🐙 [GitHub](https://github.com/NagaMallesh)

---
⭐ **If you found this project helpful, please give it a star!** ⭐