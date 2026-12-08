import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def plot_ridge(lambda_values, mse_train_list, mse_test_list, norm_coeffs):

    plt.semilogx(lambda_values, mse_train_list, label="Training MSE")
    plt.semilogx(lambda_values, mse_test_list, label="Testing MSE")
    plt.xlabel("Lambda Values")
    plt.ylabel("Error (MSE)")
    plt.title("Ridge: MSE w/ Lambda variations")
    plt.legend()
    plt.grid(True)

    plt.show()

    plt.semilogx(lambda_values, norm_coeffs, label="L2 Norm")
    plt.xlabel("Lambda Values")
    plt.ylabel("Norm Coeffs")
    plt.title("Ridge: Norm coeffs w/ Lambda variations")
    plt.legend()
    plt.grid(True)

    plt.show()


def plot_lasso(lambda_values, mse_train_list, mse_test_list, sparsity_list, selected_features_list):

    plt.figure()
    plt.semilogx(lambda_values, mse_train_list, label="Training MSE")
    plt.semilogx(lambda_values, mse_test_list, label="Testing MSE")
    plt.xlabel("Lambda")
    plt.ylabel("MSE")
    plt.title("LASSO: MSE vs Lambda")
    plt.legend()
    plt.grid(True)

    plt.figure()
    plt.semilogx(lambda_values, sparsity_list)
    plt.xlabel("Lambda")
    plt.ylabel("Sparsity")
    plt.title("LASSO: Sparsity vs Lambda")
    plt.grid(True)

    plt.figure()
    plt.semilogx(lambda_values, selected_features_list)
    plt.xlabel("Lambda")
    plt.ylabel("Number of Selected Sensors")
    plt.title("LASSO: Selected Sensors vs Lambda")
    plt.grid(True)

    plt.figure()
    plt.scatter(selected_features_list, mse_train_list, label="Training MSE")
    plt.scatter(selected_features_list, mse_test_list, label="Testing MSE")
    plt.xlabel("Number of Selected Sensors")
    plt.ylabel("MSE")
    plt.title("LASSO: Predictive Performance vs Selected Sensors")
    plt.legend()
    plt.grid(True)
    plt.show()
