
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima_process import arma2ma
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pandas as pd
import statsmodels.api as sm
import cvxpy as cp

def design_matrix(x, s1, s2):
    """
    Build ReLU changepoint design matrix for given x, s1, s2.
    """
    return np.column_stack((
        np.ones(len(x)),
        x,
        np.maximum(0.0, x - s1),
        np.maximum(0.0, x - s2),
    ))


def rss_s1s2(s1, s2, y):
    """RSS for given s1, s2 on series y"""
    n = len(y)
    x = np.arange(1, n + 1, dtype=float)
    X = design_matrix(x, s1, s2)
    md = sm.OLS(y, X).fit()
    return float(np.sum(md.resid ** 2))


def find_s1_s2(y, s1_start_idx, s1_end_idx, s2_start_idx, s2_end_idx):
    """
    Grid search
    Returns (s1_hat, s2_hat) that minimize RSS.
    """
    best_rss = np.inf
    s1_hat = None
    s2_hat = None

    s1_vals = np.arange(s1_start_idx, s1_end_idx, dtype=float)
    s2_vals = np.arange(s2_start_idx, s2_end_idx, dtype=float)

    for s1 in s1_vals:
        for s2 in s2_vals:
            if s2 <= s1:
                continue
            rss_val = rss_s1s2(s1, s2, y)
            if rss_val < best_rss:
                best_rss = rss_val
                s1_hat, s2_hat = s1, s2

    print(f"Estimated changepoints: s1 = {s1_hat:.1f}, s2 = {s2_hat:.1f}")
    return s1_hat, s2_hat


def fit_relu(y, s1_hat, s2_hat):
    """
    Fit ReLU changepoint model on y using given s1_hat, s2_hat.
    Returns (model, fitted_values, betas).
    """
    n = len(y)
    x = np.arange(1, n + 1, dtype=float)
    X = design_matrix(x, s1_hat, s2_hat)
    md = sm.OLS(y, X).fit()
    return md, md.fittedvalues, md.params  


def rmse_relu(y_train, y_test, s1_hat, s2_hat):
    """
    Fit the ReLU changepoint model on y_train and compute RMSE on y_test.
    s1_hat and s2_hat are changepoints on the time index scale of the TRAIN series (1..n_train).
    """
    # Fit on train
    n_train = len(y_train)
    x_train = np.arange(1, n_train + 1, dtype=float)
    X_train = design_matrix(x_train, s1_hat, s2_hat)
    md_hat = sm.OLS(y_train, X_train).fit()
    beta0, beta1, beta2, beta3 = md_hat.params

    # Build x for test period 
    k = len(y_test)
    x_test = np.arange(n_train + 1, n_train + k + 1, dtype=float) # building here

    y_pred = (
        beta0
        + beta1 * x_test
        + beta2 * np.maximum(0.0, x_test - s1_hat)
        + beta3 * np.maximum(0.0, x_test - s2_hat)
    )

    rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))
    print("RMSE ReLU model:", rmse)
    return rmse, y_pred


def plot_changepoint(t, y, s1_hat, s2_hat, title="PCEPI with changepoints"):
    """
    t: datetime index/Series
    y: series values
    s1_hat, s2_hat: changepoints on index scale (1..len(y))
    """
    idx_s1 = int(round(s1_hat))
    idx_s2 = int(round(s2_hat))

    # map index 
    date_s1 = t.iloc[idx_s1 - 1]
    date_s2 = t.iloc[idx_s2 - 1]

    plt.figure(figsize=(9, 5))
    plt.xlabel("Time")
    plt.ylabel("PCEPI")

    plt.plot(t, y, color="black", label="PCEPI")

    plt.axvline(date_s1, color="blue", linestyle="--",
                label=f"$s_1$ = {date_s1.date()}")
    plt.axvline(date_s2, color="green", linestyle="--",
                label=f"$s_2$ = {date_s2.date()}")

    plt.title(title)
    plt.legend()
    plt.gcf().autofmt_xdate()
    plt.show()


# RMSE on a full series
def rmse_relu_full(y, s1_hat, s2_hat):
    md_full, y_fitted, betas = fit_relu(y, s1_hat, s2_hat)
    rmse_full = np.sqrt(np.mean((y - y_fitted) ** 2))
    print("In-sample RMSE (full series):", rmse_full)
    return rmse_full, md_full, y_fitted