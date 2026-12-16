# FYP-FederatedLearning
# Federated Learning for SME Sales Forecasting

## Overview

This project explores the use of **Federated Learning (FL)** for sales forecasting across multiple Small and Medium Enterprises (SMEs).

The goal is to allow multiple SMEs to collaboratively train a shared machine learning model **without sharing their raw business data**, while still benefiting from the collective learning across participants.

The project was developed as my Final Year Project at Nanyang Technological University (NTU).

## What I Built

I developed an end-to-end federated learning system that includes:

- Simulation of multiple SME clients using non-IID sales data
- Federated training using the **FedAvg** algorithm
- MLP-based forecasting models
- Comparison against centralized machine learning baselines
- Model evaluation using multiple performance metrics
- Experiment orchestration across federated and centralized settings
- A **Streamlit-based interface** for running experiments and visualizing results

## Dataset

The project uses the **Rossmann Store Sales dataset** from Kaggle.

The data was partitioned across multiple simulated SME clients to create a **non-IID federated learning environment**, where each client has different data distributions.

## System Workflow

1. Load and preprocess the sales dataset
2. Partition data across multiple SME clients
3. Train local models independently on each client
4. Aggregate local model parameters using **Federated Averaging (FedAvg)**
5. Update the global model
6. Repeat the federated training process across multiple rounds
7. Evaluate the global model and individual client performance
8. Compare results against centralized baselines
9. Visualize results through the Streamlit interface

## Models and Evaluation

The federated learning model uses a Multi-Layer Perceptron (MLP).

The project also compares federated performance against centralized models, including:

- Centralized MLP
- Ridge Regression

Models were evaluated using metrics such as:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R²
- F1-score where applicable

## Tech Stack

- Python
- Flower
- Machine Learning / Neural Networks
- Pandas
- NumPy
- scikit-learn
- Streamlit
- Matplotlib

## Key Learnings

This project helped me develop practical experience in:

- Designing federated learning systems
- Working with non-IID distributed data
- Evaluating model performance across different clients
- Building end-to-end ML workflows
- Translating model outputs into an interactive user-facing application

One key learning was that federated learning performance depends significantly on differences in client data distributions, making client-level evaluation just as important as evaluating the global model.

## Limitations and Future Improvements

Potential areas for further development include:

- Testing with a larger number of federated clients
- Exploring additional aggregation algorithms beyond FedAvg
- Improving robustness to highly imbalanced client data
- Adding privacy-preserving techniques such as differential privacy
- Testing communication-efficiency strategies
- Deploying the system in a real multi-organization environment rather than a simulated setup
