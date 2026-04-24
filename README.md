# CIFAR-10 CNN Image Classifier

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify images from the CIFAR-10 dataset into 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

## Model Architecture

- 2× Conv2D + MaxPooling blocks
- Fully connected Dense layer (128 units, ReLU)
- Dropout (0.5) for regularization
- Softmax output over 10 classes

## Results

| Metric    | Score     |
|-----------|-----------|
| Accuracy  | ~65–75%   |
| Precision | ~65–75%   |
| Recall    | ~65–75%   |
| F1 Score  | ~65–75%   |

> Update the table above with your actual run results.

## Requirements

```bash
pip install tensorflow numpy matplotlib scikit-learn
```

## Usage

```bash
python main.py
```

This will:
1. Download and preprocess CIFAR-10 (auto via Keras)
2. Train for 20 epochs with a batch size of 64
3. Print accuracy, precision, recall, and F1 score
4. Display training/validation accuracy and loss curves

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — 60,000 32×32 color images across 10 classes (50k train / 10k test).