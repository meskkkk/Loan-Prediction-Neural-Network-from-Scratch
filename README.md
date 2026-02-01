# Neural Networks Project - Loan Prediction Analysis

## 📋 Table of Contents

- [Overview](#overview)
- [Project Description](#project-description)
- [Dataset Information](#dataset-information)
- [Installation](#installation)
- [Requirements](#requirements)
- [Usage](#usage)
- [Implementation Details](#implementation-details)
- [Model Performance](#model-performance)
- [Optimizers Comparison](#optimizers-comparison)
- [Hyperparameter Tuning](#hyperparameter-tuning)

## Overview

This project implements a **neural network from scratch** for loan approval prediction. The model is built using only NumPy (no high-level frameworks for the core implementation), providing deep insights into forward propagation, backpropagation, and optimization algorithms.

## Project Description

This project demonstrates the complete implementation of a neural network for binary classification:

- **From-Scratch Neural Network**: Complete implementation of forward propagation, backpropagation, and gradient descent
- **Custom Optimizers**: Implementation of Adam and RMSprop optimizers from scratch
- **Data Preprocessing**: Full pipeline including encoding, scaling, and feature selection
- **Performance Optimization**: Systematic hyperparameter tuning and architecture exploration
- **Framework Comparison**: Uses TensorFlow to guide hyperparameter selection, then applies findings to custom implementation

### Key Features

1. **Data Preprocessing**: Label encoding, one-hot encoding, feature scaling, correlation analysis
2. **Neural Network from Scratch**: Xavier initialization, ReLU/Sigmoid activations, forward/backward propagation
3. **Custom Optimizers**: Adam and RMSprop implementations
4. **Comprehensive Testing**: Multiple trials for learning rate, architecture, activation functions, and epochs
5. **Visualization**: Distribution plots, correlation heatmaps, training metrics

## Dataset Information

### File: `loan_data.csv`

The dataset contains loan application records with applicant information and loan outcomes.

**Features in the Dataset:**

- **person_age**: Age of the loan applicant
- **person_gender**: Gender of the applicant
- **person_education**: Education level
- **person_income**: Annual income
- **person_home_ownership**: Home ownership status (e.g., rent, own, mortgage)
- **loan_amnt**: Loan amount requested
- **loan_intent**: Purpose of the loan (e.g., education, medical, personal)
- **loan_int_rate**: Interest rate
- **loan_percent_income**: Loan amount as percentage of income
- **previous_loan_defaults_on_file**: Whether applicant has previous defaults
- **loan_status**: Target variable (0 = Not Approved, 1 = Approved)

### Data Preprocessing Performed

1. **Data Loading and Exploration**
   - Dataset inspection (head, info, describe)
   - Missing value checks
   - Duplicate detection

2. **Outlier Removal**
   - Age outliers removed using 99th percentile

3. **Encoding**
   - **Label Encoding**: person_gender, previous_loan_defaults_on_file
   - **One-Hot Encoding**: person_home_ownership, loan_intent, person_education

4. **Feature Selection**
   - Correlation analysis with target variable
   - Dropping features with correlation between -0.05 and 0.05

5. **Feature Scaling**
   - MinMax scaling for: person_income, loan_amnt, loan_int_rate, loan_percent_income

6. **Train-Test Split**
   - 80% training, 20% testing (random_state=42)

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager
- Jupyter Notebook

### Setup Instructions

1. **Navigate to the project directory**

   ```bash
   cd "c:\MESK\projects\neural networks project"
   ```

2. **Install required packages**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn tensorflow jupyter
   ```

## Requirements

**Core Libraries:**

- **numpy** - Numerical computing and array operations
- **pandas** - Data manipulation and analysis
- **matplotlib** - Data visualization
- **seaborn** - Statistical visualizations

**Machine Learning:**

- **scikit-learn** - Data preprocessing (LabelEncoder, OneHotEncoder, MinMaxScaler, train_test_split)
- **tensorflow/keras** - Used for hyperparameter tuning and comparison only

**Development:**

- **jupyter** - Interactive notebook environment

## Usage

### Running the Notebook

1. **Launch Jupyter Notebook**

   ```bash
   jupyter notebook
   ```

2. **Open `neural networks project.ipynb`**

3. **Execute cells sequentially** - The notebook is organized in the following sections:

### Notebook Structure

#### **Section 1: Data Preprocessing**

- Import libraries (pandas, numpy, matplotlib, seaborn, scikit-learn)
- Load `loan_data.csv`
- Explore data (head, info, describe, missing values, duplicates)
- Visualize loan status distribution and numerical feature distributions
- Remove age outliers (99th percentile)
- Check unique values in categorical columns
- Apply label encoding (gender, previous_loan_defaults)
- Apply one-hot encoding (home_ownership, loan_intent, education)
- Correlation analysis and feature selection
- Correlation heatmap visualization
- MinMax scaling for numerical features
- Train-test split (80-20)

#### **Section 2: Forward Propagation**

Functions implemented:

- `initialize_parameters()` - Xavier initialization for weights and biases
- `relu()`, `sigmoid()` - Activation functions
- `forward_propagation()` - Compute forward pass through network
- `compute_cost()` - Binary cross-entropy loss
- `accuracy()` - Calculate model accuracy
- `drivative_relu()` - ReLU derivative for backpropagation

#### **Section 3: Backward Propagation**

Functions implemented:

- `backward()` - Compute gradients using chain rule
- `update()` - Update parameters using gradients
- `predict()` - Generate predictions with threshold 0.5
- `Neural_Network()` - Training loop with SGD

**Training the basic model:**

- Architecture: [input_features, 64, 64, 1]
- 50 epochs, learning rate 0.01
- Prints accuracy before training, then cost and accuracy per epoch

#### **Section 4: Optimizers**

Custom implementations from scratch:

- `adam_update()` - Adam optimizer (momentum + adaptive learning rates)
- `rmsprop_update()` - RMSprop optimizer (adaptive learning rates)
- `Neural_Network_with_optimizer()` - Training with selectable optimizer

**Comparison training:**

- Both Adam and RMSprop trained for 50 epochs with learning_rate=0.001
- Test set evaluation for both optimizers
- Analysis shows Adam performs better

#### **Section 5: Achieving Better Accuracy**

Strategy explanation: Use TensorFlow to quickly identify optimal hyperparameters, then apply to from-scratch model

**TensorFlow Models:**

- Build models with Adam and RMSprop optimizers
- Architecture: [128, 64, 64, 1]
- Batch size: 64, epochs: 50
- Evaluate test accuracy

**Hyperparameter Tuning Trials:**

1. **Learning Rate**: Test [0.001, 0.01, 0.1]
2. **Hidden Layers**: Test [[64, 64], [128, 64], [128, 128, 64]]
3. **Neurons per Layer**: Test [[32, 32], [64, 32], [128, 64]]
4. **Beta Parameters**: Test [(0.9, 0.999), (0.85, 0.995), (0.8, 0.99)]
5. **Epochs**: Test [20, 50, 100]
6. **Activation Functions**: Test relu vs tanh

## Implementation Details

### Neural Network Architecture

The from-scratch implementation includes:

**Initialization:**

- Xavier initialization: `scale = sqrt(2 / (n_in + n_out))`
- Weights initialized with scaled random normal distribution
- Biases initialized to zeros

**Activations:**

- **ReLU** for hidden layers: `max(0, z)`
- **Sigmoid** for output layer: `1 / (1 + e^(-z))`

**Loss Function:**

- Binary Cross-Entropy: `-(1/m) * sum(y*log(h) + (1-y)*log(1-h))`

**Optimizers:**

1. **Standard Gradient Descent:**
   - θ = θ - α \* ∇L

2. **Adam Optimizer:**
   - First moment: m = β₁ _ m + (1 - β₁) _ ∇L
   - Second moment: v = β₂ _ v + (1 - β₂) _ ∇L²
   - Bias correction: m̂ = m / (1 - β₁ᵗ), v̂ = v / (1 - β₂ᵗ)
   - Update: θ = θ - α \* m̂ / (√v̂ + ε)

3. **RMSprop Optimizer:**
   - Cache: s = β _ s + (1 - β) _ ∇L²
   - Update: θ = θ - α \* ∇L / (√s + ε)

**Training Process:**

- Stochastic Gradient Descent (update after each sample)
- Forward propagation for all layers
- Compute cost and accuracy
- Backpropagation to compute gradients
- Update parameters using selected optimizer

## Model Performance

### Baseline Model Results

- **Architecture**: [input_features, 64, 64, 1]
- **Optimizer**: Standard gradient descent
- **Learning Rate**: 0.01
- **Epochs**: 50
- Results documented in notebook outputs

### Optimizer Comparison

- **Adam**: Better convergence, higher accuracy
- **RMSprop**: Slower convergence, slightly lower accuracy
- **Conclusion**: Adam is more effective for this dataset

### TensorFlow Benchmark

- **Adam Test Accuracy**: ~92%
- **RMSprop Test Accuracy**: Documented in notebook
- Used to validate hyperparameter choices

## Optimizers Comparison

**Why Adam Performs Better:**

1. Combines momentum (first moment) and adaptive learning rates (second moment)
2. More effective handling of sparse gradients
3. Better adaptation to varying feature importance
4. Faster convergence in noisy data scenarios

**RMSprop Characteristics:**

- Uses only second moment (squared gradients)
- Simpler than Adam
- Can be less adaptive with complex feature interactions

## Hyperparameter Tuning

The project systematically explores:

1. **Learning Rate** - Balance between convergence speed and stability
2. **Network Depth** - Number of hidden layers affects capacity
3. **Network Width** - Neurons per layer affects expressiveness
4. **Adam Parameters** - Beta1 (momentum) and Beta2 (adaptive rate decay)
5. **Training Duration** - Number of epochs vs overfitting risk
6. **Activation Functions** - ReLU vs Tanh for hidden layers

**Approach:**

- First use TensorFlow for rapid experimentation
- Identify best configurations efficiently
- Transfer optimal settings to from-scratch implementation
- Achieve ~92% accuracy while maintaining full implementation control

---

**Note**: This is an educational project demonstrating neural network implementation from first principles. The from-scratch approach provides deep understanding of backpropagation, optimization algorithms, and gradient descent mechanics.
