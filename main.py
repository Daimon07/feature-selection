import pandas as pd
import numpy as np

from data import load_data
from preprocessing import preprocess
from models import ols, ridge, lasso_cd
from evaluation import mse, sparsity
from plots import plot_ridge, plot_lasso


x, y = load_data()

passed = (y[:, 0] == -1).sum()
failed = (y[:, 0] == 1).sum()
failure_rate = (failed / (failed + passed)) * 100

shapeX = np.shape(x)
shapeY = np.shape(y)
missingValues = np.isnan(x).sum(axis=0)
maxNan = missingValues.max(axis=0)
totalNan = missingValues.sum(axis=0)

x_train, x_test, y_train, y_test = preprocess(x, y)
"""
beta, residuals, rank, singular_values = ols(x_train, y_train)

y_test_ones = np.ones((y_test.shape[0], 1))
y_train_pred = x_train @ beta
y_test_pred = x_test @ beta

mse_train, mse_test = mse(y_train_pred, y_test_pred, y_train, y_test)

max_coeff = np.max(beta)
norm = np.linalg.norm(beta)


identity_matrix = np.eye(x_train.shape[1])
identity_matrix[0, 0] = 0
lambda_values = np.logspace(-3, 12, 20)

mse_train_ridge_list = []
mse_test_ridge_list = []
norm_coeffs_ridge_list = []

for lam in lambda_values:
    beta_ridge = ridge(x_train, y_train, lam, identity_matrix)

    y_train_pred_ridge = x_train @ beta_ridge
    y_test_pred_ridge = x_test @ beta_ridge

    mse_train, mse_test = mse(y_train_pred_ridge, y_test_pred_ridge, y_train, y_test)    
    coeffs = np.sum((beta_ridge[1:])**2)

    mse_train_ridge_list.append(mse_train)
    mse_test_ridge_list.append(mse_test)
    norm_coeffs_ridge_list.append(coeffs)

"""

lambda_values = np.logspace(0, 3, 20)
mse_train_lasso_list = []
mse_test_lasso_list = []
sparsity_list = []
selected_features_list = []

for lam in lambda_values:

    beta_lasso = lasso_cd(x_train, y_train, lam)

    y_train_pred_lasso = x_train @ beta_lasso
    y_test_pred_lasso = x_test @ beta_lasso

    mse_train, mse_test = mse(y_train_pred_lasso, y_test_pred_lasso, y_train, y_test)

    selected = np.count_nonzero(beta_lasso[1:])
    total = beta_lasso[1:].size

    sparsity = 1 - selected / total

    mse_train_lasso_list.append(mse_train)
    mse_test_lasso_list.append(mse_test)
    sparsity_list.append(sparsity)
    selected_features_list.append(selected)

plot_lasso(lambda_values, mse_train_lasso_list, mse_test_lasso_list, sparsity_list, selected_features_list)