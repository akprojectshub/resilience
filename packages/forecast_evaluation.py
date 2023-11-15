from sklearn.metrics import mean_squared_error, mean_absolute_error
from packages import utilities as util
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

from packages.axillary_classes import Diagnostics
from sklearn.metrics import mean_absolute_percentage_error



def calculate_accuracy(true_values, forecast_values):
    mse = mean_squared_error(true_values, forecast_values)
    mae = mean_absolute_error(true_values, forecast_values)
    mape = mean_absolute_percentage_error(true_values, forecast_values)
    bias = (forecast_values - true_values).mean()

    result = {'MAE': mae, 'MSE': mse,  'MAPE': mape, 'BIAS': bias}

    return pd.DataFrame([result])


def calc_forecast_accuracy(all_diagnostics, all_models, data_object):
    kpi = data_object.kpi
    # Select optimal model
    var_model_id = util.get_optimal_model_id(all_diagnostics)
    var_model = util.get_opt_model(all_diagnostics, all_models)
    opt_model_diagnostics = all_diagnostics[all_diagnostics.model_id == var_model_id].copy(deep=True)

    # Select test relevant test data
    data_clean_train, data_clean_test = util.get_train_and_test_data_splits(all_diagnostics, all_models)
    data_clean_test_scope = data_clean_test[var_model.names]

    results = []
    lag_order = var_model.k_ar
    max_forecast_period = int(len(data_clean_test)*0.10)
    for period in range(1, max_forecast_period + 1):
        forecast_input = data_clean_test_scope.values[:lag_order]
        forecast = var_model.forecast(y=forecast_input, steps=period)
        forecast_df = pd.DataFrame(forecast, index=data_clean_test_scope.index[lag_order:lag_order+period], columns=data_clean_test_scope.columns)
        forecast_df_kpi = forecast_df[[kpi]].copy(deep=True).values
        actual = data_clean_test_scope[kpi].values[lag_order:lag_order+period]
        accuracy_row = calculate_accuracy(actual, forecast_df_kpi)
        accuracy_row['Forecast Period'] = period
        results.append(accuracy_row)

    results_df = pd.concat(results, ignore_index=True)

    results_df[Diagnostics.model_id.value] = opt_model_diagnostics[Diagnostics.model_id.value].iloc[0]
    results_df[Diagnostics.log_name.value] = opt_model_diagnostics[Diagnostics.log_name.value].iloc[0]
    results_df[Diagnostics.window.value] = opt_model_diagnostics[Diagnostics.window.value].iloc[0]
    results_df[Diagnostics.wucd.value] = opt_model_diagnostics[Diagnostics.wucd.value].iloc[0]
    results_df[Diagnostics.trend.value] = opt_model_diagnostics[Diagnostics.trend.value].iloc[0]
    results_df[Diagnostics.var_p.value] = opt_model_diagnostics[Diagnostics.var_p.value].iloc[0]

    return results_df