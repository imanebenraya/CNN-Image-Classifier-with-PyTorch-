# CNN Digit Recognition with PyTorch

This project implements a **Convolutional Neural Network (CNN)** using **PyTorch** to classify handwritten digits from the [MNIST dataset](http://yann.lecun.com/exdb/mnist/).

The model achieves **98.85% accuracy** on the test set.

## Project Structure

CNN_Pytorch/
│
├── cnn_pytorch.py # Training script (builds and trains the CNN model)
├── test_model.py # Testing script (loads the saved model and evaluates accuracy)
├── model_state.pth # Saved model weights (recommended for reuse)
├── model_full.pth # Full saved model (architecture + weights)
├── Data/ # MNIST dataset (downloaded automatically by torchvision)
└── README.md # Project description

## How to Run

### 1️Install Dependencies
Make sure you have Python 3.8+ installed, then install the required libraries:
```bash

pip install torch torchvision

2️Train the Model

Run the training script:
python cnn_pytorch.py

This will train the CNN on the MNIST training set for 3 epochs.

The trained weights will be saved in:
model_state.pth (weights only)
model_full.pth (full model)

3️Test the Model

Run the testing script:
python test_model.py

Expected output: 
Test Accuracy: 98.85%
Model Architecture
 
Input (1x28x28 grayscale image)
↓ Conv2D(1→32, kernel=3, padding=1) + ReLU + MaxPool(2x2)
↓ Conv2D(32→64, kernel=3, padding=1) + ReLU + MaxPool(2x2)
↓ Flatten
↓ Fully Connected (64*7*7 → 128) + ReLU
↓ Fully Connected (128 → 10)
↓ Output logits


Results

Training Dataset: MNIST (60,000 images)
Testing Dataset: MNIST (10,000 images)
Accuracy: 98.85% on test set

Notes
The project supports GPU acceleration if available (CUDA).
model_state.pth is the preferred way to save/load models in PyTorch.
You can modify the scripts to work with your own digit images for custom predictions.

Author
Developed by Imane Benraya

 

 