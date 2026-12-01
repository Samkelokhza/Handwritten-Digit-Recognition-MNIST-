# CNN for MNIST Classification

A Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify handwritten digits (0–9) from the MNIST dataset.

## Overview

This project trains a CNN on the MNIST dataset to recognize handwritten digits. It covers the full pipeline: data loading, preprocessing, model building, training, and evaluation.

## Features

- Loads and preprocesses the MNIST dataset (normalization + one-hot encoding)
- Builds a CNN with convolutional, pooling, and dense layers
- Trains for 5 epochs with a 10% validation split
- Evaluates accuracy on the 10,000-image test set
