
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


def search_arima_pdq(ylog, pmax, dmax, qmax): 

    import warnings
    warnings.filterwarnings("ignore")

    dt = ylog

    results = []

    for p in range(pmax + 1):
        for d in range(dmax + 1):
            for q in range(qmax + 1):

                try:
                    model = ARIMA(dt, order=(p, d, q)).fit()

                    results.append({
                        'p': p, 'd': d, 'q': q,
                        'AIC': model.aic,
                        'BIC': model.bic
                    })

                except Exception as e:
                    print(f"ARIMA({p},{d},{q}) failed: {e}")
                    continue

    # Convert to DataFrame
    results_df = pd.DataFrame(results)

    # Best models
    best_aic_model = results_df.loc[results_df['AIC'].idxmin()]
    best_bic_model = results_df.loc[results_df['BIC'].idxmin()]

    print("Best model by AIC:")
    print(best_aic_model)

    print("\nBest model by BIC:")
    print(best_bic_model)


def rmse_arima(model, y_test):
    """
    Compute RMSE for a fitted ARIMA model over the test set horizon.
    The model must be already fitted on the training set.
    """
    k = len(y_test)  # forecast horizon = length of test data

    # Forecast k steps ahead
    f = model.get_forecast(steps=k).predicted_mean

    # Convert back from log if needed
    # If the model was fit on log(y), apply exp()
    f = np.exp(f)

    # Ensure alignment
    y_true = y_test.values
    y_pred = f

    # RMSE computation
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    return float(rmse)

