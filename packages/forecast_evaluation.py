from packages import utilities as util
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from packages.axillary_classes import Diagnostics, ForecastAccuracy
from sklearn.metrics import mean_absolute_percentage_error

def calc_forecast_bias(true_values, forecast_values):
    return true_values - forecast_values


def calc_forecast_bias_sum(true_values, forecast_values):
    return sum(true_values - forecast_values)


def calc_forecast_bias_avg(true_values, forecast_values):
    return np.mean(true_values - forecast_values)


def calc_forecast_bias_normalized(true_values, forecast_values):
    nominator = sum(true_values - forecast_values)
    denominator = sum(true_values + forecast_values)
    nfb = nominator / denominator
    return nfb


def calc_root_mean_squared_error(true_values, forecast_values):
    mse = mean_squared_error(true_values, forecast_values)
    rmse = np.sqrt(mse)
    return rmse


def calc_normalized_deviation(true_values, forecast_values):

    errors = sum(abs(true_values - forecast_values))
    actuals = sum(abs(true_values))
    normalized_deviation = errors / actuals

    return normalized_deviation


def calc_mean_percentage_error(actual_values, forecast_values):
    mps = np.mean((actual_values - forecast_values) / actual_values)
    return mps




def calc_mean_average_percentage_error(true_values, forecast_values):
    mape = mean_absolute_percentage_error(true_values, forecast_values)
    return mape



def calc_weighted_average_percentage_error(true_values, forecast_values):
    nominator = sum(abs(true_values - forecast_values))
    denominator = sum(abs(true_values))
    wape = nominator / denominator
    return wape



def calc_mean_absolute_scaled_error(true_values, forecast_values, true_train_values):

    # Using Mean Average Error for the benchmark
    errors = np.mean(abs(true_values - forecast_values))
    mae_based_normalization = sum(abs(true_train_values[1:] - true_train_values[:-1])) / (len(true_train_values)-1)

    scaled_error = errors / mae_based_normalization

    return scaled_error



def calc_forecast_accuracy_measures(actual_values, forecast_values, true_train_values):

    mae = mean_absolute_error(actual_values, forecast_values)
    mpe = calc_mean_percentage_error(actual_values, forecast_values)
    mse = mean_squared_error(actual_values, forecast_values)
    rmse = calc_root_mean_squared_error(actual_values, forecast_values)
    bias = calc_forecast_bias_sum(actual_values, forecast_values)
    bias_avg = calc_forecast_bias_avg(actual_values, forecast_values)
    bias_norm = calc_forecast_bias_normalized(actual_values, forecast_values)
    mape = calc_mean_average_percentage_error(actual_values, forecast_values)
    wape = calc_weighted_average_percentage_error(actual_values, forecast_values)
    mase = calc_mean_absolute_scaled_error(actual_values, forecast_values, true_train_values)
    #nd = calc_normalized_deviation(actual_values, forecast_values)

    result = {ForecastAccuracy.mae.value: mae,
              ForecastAccuracy.mpe.value: mpe,
              ForecastAccuracy.mse.value: mse,
              ForecastAccuracy.rmse.value: rmse,
              ForecastAccuracy.bias.value: bias,
              ForecastAccuracy.bias_avg.value: bias_avg,
              ForecastAccuracy.bias_norm.value: bias_norm,
              ForecastAccuracy.mape.value: mape,
              ForecastAccuracy.wape.value: wape,
              #ForecastAccuracy.nd.value: nd,
              ForecastAccuracy.mase.value: mase}

    return pd.DataFrame([result])


def calc_forecast_accuracy(var_model, train_set, test_set, max_forecast_period, data_object):

    results = []
    # Select past values used from the trains set for the forecast
    lag_order = var_model.k_ar
    # Select test relevant test data
    test_set_scope = test_set[var_model.names]
    train_set_scope = train_set[var_model.names]

    trained_kpi_values = train_set_scope[[data_object.kpi]].copy(deep=True).values.flatten()


    for period in range(1, min(max_forecast_period + 1, len(test_set_scope))):
        forecast_input = train_set_scope.values[-lag_order:]
        forecast = var_model.forecast(y=forecast_input, steps=period)
        forecast_df = pd.DataFrame(forecast, index=test_set_scope.index[:period], columns=test_set_scope.columns)
        forecast_df_kpi = forecast_df[[data_object.kpi]].copy(deep=True).values.flatten()
        actual = test_set_scope[data_object.kpi].values[:period]
        accuracy_row = calc_forecast_accuracy_measures(actual, forecast_df_kpi, trained_kpi_values)
        accuracy_row['Forecast Period'] = period
        results.append(accuracy_row)

    results_df = pd.concat(results, ignore_index=True)
    #results_df[ForecastAccuracy.train_set_size.value] = len(train_set_scope)
    #results_df[ForecastAccuracy.train_set_size_rel.value] = round(len(train_set_scope) / len(data_object.log), 4) *100

    return results_df


def extend_results_with_model_info(results_df, all_diagnostics, var_model, model_id):
    model_diagnostics = all_diagnostics[all_diagnostics.model_id == model_id].copy(deep=True)

    results_df[Diagnostics.log_name.value] = model_diagnostics[Diagnostics.log_name.value].iloc[0]

    #results_df[Diagnostics.model_id.value] = model_diagnostics[Diagnostics.model_id.value].iloc[0]
    #results_df[Diagnostics.window.value] = model_diagnostics[Diagnostics.window.value].iloc[0]
    #results_df[Diagnostics.wucd.value] = model_diagnostics[Diagnostics.wucd.value].iloc[0]
    #results_df[Diagnostics.trend.value] = model_diagnostics[Diagnostics.trend.value].iloc[0]
    #results_df[Diagnostics.model_order.value] = model_diagnostics[Diagnostics.model_order.value].iloc[0]
    #results_df[Diagnostics.model_order.value] = model_diagnostics[Diagnostics.model_order.value].iloc[0]
    #results_df[Diagnostics.features_model_name.value] = str(var_model.names)

    return results_df

def accuracy_analysis(all_diagnostics, all_models, data_object, max_forecast_period: int = 10):

    forecast_accuracy_all = pd.DataFrame()

    # Select accepted model ids
    #accepted_model_ids = util.get_accepted_model_ids(all_diagnostics)
    opt_model_id = util.get_optimal_model_id(all_diagnostics)
    inscope_model_ids = [opt_model_id]

    for model_id in inscope_model_ids:
        var_model, train_set, test_set = util.get_var_model_and_datasets(model_id, all_models)

        # Calculate forecast accuracy
        forecast_accuracy = calc_forecast_accuracy(var_model, train_set, test_set, max_forecast_period, data_object)

        # Extend results with model info
        forecast_accuracy = extend_results_with_model_info(forecast_accuracy, all_diagnostics, var_model, model_id)

        # Append to the overall dataframe
        forecast_accuracy_all = pd.concat([forecast_accuracy_all, forecast_accuracy], ignore_index=True)

    # Melt the dataframe to reshape it
    melted_df = pd.melt(forecast_accuracy_all, id_vars=['Forecast Period', 'log_name'], var_name='Measures',
                        value_name='Values')

    # Pivot the melted dataframe
    pivoted_df = melted_df.pivot_table(index=['log_name', 'Measures'], columns='Forecast Period',
                                       values='Values').reset_index()

    return pivoted_df
