# Sentiment_analysis
The goal of this project is to design a classifier to use for sentiment analysis of product reviews. The training set consists of reviews written by Amazon customers for various food products. The reviews, originally given on a 5 point scale, have been adjusted to a +1 or -1 scale, representing a positive or negative review, respectively.

## 📋 Overview

This project implements a binary sentiment classification system based on:
- **Bag of Words (BoW)**: textual feature extraction
- **Hinge Loss**: loss function for linear classification
- **Perceptron Algorithm**: learning algorithm for classification

Models are trained on product review datasets and evaluated on validation and test sets.

## 🎯 Objectives

- Build a vocabulary dictionary from training texts
- Extract Bag of Words features for each review
- Implement and optimize linear classification algorithms
- Evaluate performance on validation and test sets

## 📁 Project Structure

Sentiment_analysis/

├── main.py                 # Main entry point - data loading and processing

├── project1.py            # Algorithm implementations (Perceptron, Hinge Loss, BoW)

├── utils.py               # Utilities for data loading and visualization

├── test.py                # Test suite to validate implementations

├── stopwords.txt          # List of stopwords to ignore

├── toy_data.tsv           # Small dataset for testing

├── reviews_train.tsv      # Training data

├── reviews_val.tsv        # Validation data

├── reviews_test.tsv       # Test data

└── reviews_submit.tsv     # Submission data


## 🚀 Installation

### Requirements

- Python 3.6+
- NumPy
- Matplotlib

### Install Dependencies

```bash
pip install numpy matplotlib
```

## 📊 Usage

### Run the Analysis

```bash
python main.py
```

This will:
1. Load training, validation, and test data
2. Build the Bag of Words dictionary
3. Extract textual features
4. Train the model
5. Evaluate performance

### Run Tests

```bash
python test.py
```

## 🧪 Key Features

### 1. **Feature Extraction (Bag of Words)**
```python
dictionary = p1.bag_of_words(train_texts)
features = p1.extract_bow_feature_vectors(texts, dictionary)
```

### 2. **Hinge Loss Computation**
```python
loss = p1.hinge_loss_full(features, labels, theta, theta_0)
```

### 3. **Perceptron Algorithm**
```python
theta, theta_0 = p1.perceptron(features, labels, T)
```

## 📈 Data Format

TSV files contain reviews with the following columns:
- `sentiment`: +1 (positive) or -1 (negative)
- `text`: the review text
- `productId`: product identifier (optional)
- `userId`: user identifier (optional)
- `summary`: review title (optional)
- `helpfulY`: number of positive votes (optional)
- `helpfulN`: number of negative votes (optional)

## 🔧 Customization

### Modify Stopwords

Edit `stopwords.txt` to add or remove words to ignore when building the dictionary.

### Adjust Hyperparameters

In `main.py`, you can modify:
- Number of Perceptron iterations
- Model parameters
- Datasets used

## 📝 Expected Results

The project should produce:
- Performance metrics (accuracy, precision, recall) on validation and test sets
- Result visualizations (if matplotlib is used)
- Comparative evaluation of different algorithms

## 🐛 Testing

The test suite validates implementations by checking:
- Loss calculations
- Perceptron updates
- Correct feature extraction
- Result consistency

Run tests regularly to ensure the code works correctly.

## 📖 Key Concepts

- **Bag of Words**: text representation based on word frequency
- **Hinge Loss**: loss function used in SVM and linear classification
- **Perceptron**: simple yet powerful linear learning algorithm
- **Binary Classification**: task of classifying data into two categories

## 💡 Future Improvements

- [ ] Implement advanced algorithms (SVM, Logistic Regression)
- [ ] Threshold the number of times a word should appear in the dataset before adding them to the dictionary

