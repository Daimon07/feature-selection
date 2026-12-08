import pandas as pd
import numpy as np
from sklearn import linear_model

def ols(x_train, y_train):
    rank = np.linalg.matrix_rank(x_train)
    beta, residuals, rank, singular_values = np.linalg.lstsq(x_train, y_train, rcond=None)

    return beta, residuals, rank, singular_values


def ridge(x_train, y_train, lam, identity_matrix):
    A = (np.matrix_transpose(x_train) @ x_train) + (lam * identity_matrix)
    B = (np.linalg.matrix_transpose(x_train) @ y_train)
    beta_ridge = np.linalg.solve(A,B)

    return beta_ridge

def kkt_soft_threshold(c, lam):
    if c > lam:
        return c - lam
    elif c < -lam:
        return c + lam
    else:
        return 0
    
def lasso_cd(x_train, y_train, lam):

    n, p = x_train.shape
    y_train = y_train.ravel()
    beta_lasso = np.zeros(p)

    residual = y_train - x_train @ beta_lasso

    for k in range(1000):

        beta_old = beta_lasso.copy()

        for j in range(p):

            x_j = x_train[:, j]
            r_j = residual + x_j * beta_lasso[j]

            c_j = np.dot(x_j, r_j)
            a_j = np.dot(x_j, x_j)

            if a_j == 0:
                return;

            if j == 0:
                beta_lasso[j] = c_j / a_j
            else:
                beta_lasso[j] = kkt_soft_threshold(c_j, lam) / a_j

            residual = r_j - x_j * beta_lasso[j]

            
    return beta_lasso.reshape(-1, 1)