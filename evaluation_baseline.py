from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_pacf, plot_acf
import matplotlib.pyplot as plt
plt.style.use('seaborn-darkgrid')
from packages.axillary_classes import ForecastAccuracy
import sys
import pandas as pd
from statsmodels.tsa.api import VAR
from packages import utilities as util
from packages import configurations as config
from packages.diagnostics import model_diagnostics
from packages import visualization as visual
from packages import forecast_evaluation as forecast
from sklearn.metrics import mean_absolute_error
from packages.axillary_classes import ConfigurationNames, ResilienceScenarioSets, Disruption, Diagnostics
from packages.impulse_response_analysis import resilience_analysis_standard
from packages.impulse_response_evaluation import resilience_analysis_disruption, \
    get_actual_response, calculate_mae, accuracy_comparison
from packages.feature_calc import EventLogClass
from sklearn.model_selection import TimeSeriesSplit
from packages.forecast_evaluation import calc_forecast_accuracy_measures
from statsmodels.tsa.stattools import adfuller
import ast
from packages.utilities import creat_settings
from main import define_resilience_scenario
from pathlib import Path


def fit_AR_model(data, maxlag=None, trend='c'):
    if maxlag is None:
        nobs = len(data)
        # maxlag = int(12 * (nobs / 100.) ** (1. / 4))
        maxlag = 5

    ar_model_order = ar_select_order(data, maxlag=maxlag, glob=True)
    ar_model_fit = AutoReg(data, lags=ar_model_order.ar_lags, trend=trend).fit()
    ar_model_fit.summary()
    ar_model_fit.diagnostic_summary()
    return ar_model_fit


def model_adequacy_check(all_diagnostics):
    # check model adequacy and accept or reject it

    if all_diagnostics.empty:
        return all_diagnostics, False

    all_diagnostics[Diagnostics.model_accepted.value] = 'no'
    for i, row in all_diagnostics.iterrows():
        if row[Diagnostics.is_stable.value] is True and row[Diagnostics.is_white_noise.value] == 'fail to reject H_0':
            all_diagnostics.loc[i, Diagnostics.model_accepted.value] = 'yes'

    adequate_model_found = any(all_diagnostics[Diagnostics.model_accepted.value] == 'yes')

    return all_diagnostics, adequate_model_found


def optimal_model_selection(all_diagnostics):
    all_diagnostics[Diagnostics.model_optimal.value] = 'no'
    scope = all_diagnostics[all_diagnostics[Diagnostics.model_accepted.value] == 'yes']
    optimal_model_index = scope.aic.idxmin()
    all_diagnostics.loc[optimal_model_index, [Diagnostics.model_optimal.value]] = 'yes'

    return all_diagnostics


#

# def get_shock_per_feature()
#    return = np.sqrt(np.diag(opt_model.sigma_u)) * 2


def save_results(results, file_name):
    results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/{file_name}.csv', index=False)
    return None


def calculate_time_series(log_path, window, resilience_scenario):
    log_object = util.try_to_load_log_object(log_path, window, resilience_scenario)
    if log_object is None:
        log_object = EventLogClass(log_path, window, resilience_scenario)
        util.save_log_object_to_interim_folder(log_object, log_path, window, resilience_scenario)

    return log_object


def fit_AR_models(log_object, data_clean, resilience_scenario, percentiles, trends, model_id):
    all_models = []

    for percentile in percentiles:
        data = util.remove_workup_and_cool_down_phases(data_clean, q_level=percentile)
        data_clean_train, data_clean_test = util.split_data(log_object, data)
        # tscv = TimeSeriesSplit(n_splits=5)
        # for train_index, test_index in tscv.split(data):
        # data_clean_train = data.iloc[train_index]
        # data_clean_test = data.iloc[test_index]
        data_clean_train_temp = data_clean_train[list(resilience_scenario[ResilienceScenarioSets.kpi.value])]
        for trend in trends:
            try:
                model_fitted = fit_AR_model(data_clean_train_temp, maxlag=None, trend=trend)
                model_id += 1
                all_models.append([model_id, model_fitted, data_clean_train, data_clean_test, percentile, trend])
            except:
                print(f"Cannot fit a VAR model for '{log_object.log_name}:"
                      f" {log_object.step_freq}, {trend}, {percentile}")
                continue

    return all_models, model_id


def calc_forecast_accuracy(ar_model, train_set, test_set, max_forecast_period, data_object):
    results = []

    test_set_scope = test_set[data_object.kpi].to_frame()
    train_set_scope = train_set[data_object.kpi].to_frame()

    for period in range(1, min(max_forecast_period + 1, len(test_set_scope))):
        forecast = ar_model.forecast(steps=period)
        forecast_df = pd.DataFrame(forecast, index=test_set_scope.index[:period], columns=test_set_scope.columns)
        forecast_df_kpi = forecast_df[[data_object.kpi]].copy(deep=True).values
        actual = test_set_scope[data_object.kpi].values[:period]
        accuracy_row = calc_forecast_accuracy_measures(actual, forecast_df_kpi)
        accuracy_row['Forecast Period'] = period
        results.append(accuracy_row)

    results_df = pd.concat(results, ignore_index=True)

    return results_df


def extend_results_with_model_info(results_df, var_model):
    results_df[Diagnostics.model_id.value] = model_diagnostics[Diagnostics.model_id.value].iloc[0]
    results_df[Diagnostics.log_name.value] = model_diagnostics[Diagnostics.log_name.value].iloc[0]
    results_df[Diagnostics.window.value] = model_diagnostics[Diagnostics.window.value].iloc[0]
    results_df[Diagnostics.wucd.value] = model_diagnostics[Diagnostics.wucd.value].iloc[0]
    results_df[Diagnostics.trend.value] = model_diagnostics[Diagnostics.trend.value].iloc[0]
    results_df[Diagnostics.model_order.value] = model_diagnostics[Diagnostics.model_order.value].iloc[0]
    results_df[Diagnostics.model_order.value] = model_diagnostics[Diagnostics.model_order.value].iloc[0]
    results_df[Diagnostics.features_model_name.value] = str(var_model.names)

    return results_df


def check_autocorrelation(ar_model, significance_value=0.05):
    result_df = acorr_ljungbox(ar_model.resid, lags=ar_model.ar_lags, return_df=True)
    # The Ljung–Box test may be defined as:
    # H_{0}: The data are independently distributed (i.e. the correlations in the population from which the sample is taken are 0, so that any observed correlations in the data result from randomness of the sampling process).
    # H_{a}: The data are not independently distributed; they exhibit serial correlation.

    result_df['white_noise'] = result_df['lb_pvalue'].apply(lambda x: 'yes' if x > 0.05 else 'no')
    # Checking model adequacy—a model is adequate if residual is white noise
    # (or p value of Box-Ljung test is greater than 0.05)

    # plot_pacf(test_set_scope, lags=40)
    # plot_acf(test_set_scope, lags=40)
    # plt.show()

    return result_df


def create_AR_model_report(forecast_accuracy, data_object, ar_model, percentile, trend, model_id, train_set, test_set):
    forecast_accuracy[Diagnostics.log_name.value] = data_object.log_name
    forecast_accuracy[Diagnostics.window.value] = data_object.step_freq
    forecast_accuracy[Diagnostics.model_id.value] = model_id
    forecast_accuracy[Diagnostics.wucd.value] = percentile
    forecast_accuracy[Diagnostics.trend.value] = trend
    forecast_accuracy[Diagnostics.model_order.value] = str(ar_model.ar_lags)
    forecast_accuracy[Diagnostics.aic.value] = round(ar_model.aic, 2)
    forecast_accuracy[Diagnostics.bic.value] = round(ar_model.bic, 2)
    forecast_accuracy[Diagnostics.fpe.value] = round(ar_model.fpe, 2)
    forecast_accuracy[Diagnostics.hqic.value] = round(ar_model.hqic, 2)
    forecast_accuracy[ForecastAccuracy.train_set_size.value] = len(train_set)
    forecast_accuracy[ForecastAccuracy.train_set_size_rel.value] = round(len(test_set) / len(data_object.log), 4) * 100
    forecast_accuracy['P-values'] = str(ar_model.pvalues.to_dict())
    # Check noise whiteness
    autocorr_results = check_autocorrelation(ar_model)
    forecast_accuracy['Autocorr Ljung_Box test (p-values)'] = str(autocorr_results.lb_pvalue.values)
    forecast_accuracy[Diagnostics.is_white_noise.value] = all(x == 'yes' for x in autocorr_results.white_noise.values)

    # Check stationarity
    forecast_accuracy['Roots'] = str(ar_model.roots)
    forecast_accuracy[Diagnostics.is_stable.value] = all(x > 1 for x in ar_model.roots)
    # The roots are the solution to (1 - arparams[0]*z - arparams[1]*z**2 -…- arparams[p-1]*z**k_ar) = 0.
    # Stability requires that the roots in modulus lie outside the unit circle.

    adf, pval, usedlag, nobs, crit_vals, icbest, stationary = check_stationarity_DF_test(ar_model)
    forecast_accuracy['ADF p-values'] = pval
    forecast_accuracy['ADF lags used'] = usedlag
    forecast_accuracy['ADF icbest'] = icbest
    forecast_accuracy['ADF stationary?'] = stationary

    return forecast_accuracy


def check_stationarity_DF_test(ar_model, significance=0.05):
    # Augmented Dickey-Fuller Test - The Augmented Dickey-Fuller test is one of the most popular tests to check for stationarity. It tests the below hypothesis.
    # Null Hypothesis, H0: The time series is not stationary.
    # Alternative Hypothesis, H1: The time series is stationary.
    data = ar_model.model.data.endog
    adf, pval, usedlag, nobs, crit_vals, icbest = adfuller(data)
    # print('ADF test statistic:', adf)
    # print('ADF p-values:', pval)
    # print('ADF number of lags used:', usedlag)
    # print('ADF number of observations:', nobs)
    # print('ADF critical values:', crit_vals)
    # print('ADF best information criterion:', icbest)
    stationary = True
    if pval < significance:
        stationary = False

    return adf, pval, usedlag, nobs, crit_vals, icbest, stationary


def accuracy_analysis(all_models, data_object, max_forecast_period_percent: float = 0.05):
    forecast_accuracy_all = pd.DataFrame()
    for model_info in all_models:
        model_id, ar_model, train_set, test_set, percentile, trend = model_info
        # max_forecast_period = max(1, int(len(train_set) * max_forecast_period_percent))
        # TODO: change mack to relative max_forecast_period?
        max_forecast_period = 10
        forecast_accuracy = calc_forecast_accuracy(ar_model, train_set, test_set, max_forecast_period, data_object)
        forecast_accuracy = create_AR_model_report(forecast_accuracy, data_object, ar_model, percentile, trend,
                                                   model_id, train_set, test_set)
        forecast_accuracy_all = pd.concat([forecast_accuracy_all, forecast_accuracy], ignore_index=True)

    return forecast_accuracy_all


def approach(settings):
    all_forecast_accuracy = pd.DataFrame()
    all_models = []
    model_id = 0

    for setting in settings:
        # Extract settings
        log_path, window, percentiles, trends, resilience_scenario = setting
        # Calculated time series for all features in the resilience scenario
        data_object = calculate_time_series(log_path, window, resilience_scenario)
        # Clean-up data
        data_clean = util.data_clean_up(data_object.metrics_df)
        # Apply time series smoothing
        data_clean_smoothed = util.data_smoothing(data_clean)
        # Fit AR models
        models, model_id = fit_AR_models(data_object, data_clean_smoothed, resilience_scenario, percentiles, trends,
                                         model_id)
        forecast_accuracy = accuracy_analysis(models, data_object)
        all_forecast_accuracy = pd.concat([all_forecast_accuracy, forecast_accuracy], ignore_index=True)
        all_models.extend(models)

    # Check model adequacy and select opt model
    opt_forecast_accuracy = select_best_model(all_forecast_accuracy)

    return opt_forecast_accuracy


def select_best_model(forecast_accuracy):
    forecast_accuracy[Diagnostics.model_optimal.value] = False
    scope = forecast_accuracy[(forecast_accuracy[Diagnostics.is_white_noise.value] == True) & (
            forecast_accuracy[Diagnostics.is_stable.value] == True)]
    if scope.empty:
        return forecast_accuracy
    optimal_model_index = scope.aic.idxmin()
    model_id_opt = scope.loc[optimal_model_index].model_id
    index_rows = forecast_accuracy[forecast_accuracy.model_id == model_id_opt].index
    forecast_accuracy.loc[index_rows, [Diagnostics.model_optimal.value]] = True

    return forecast_accuracy


def paths_to_logs(path_to_log):
    # Check if path_to_log is provided
    if path_to_log is None:
        log_paths = util.load_event_log_names_new()
    else:
        log_paths = [path_to_log]
    return log_paths


def set_approach_configuration(windows=config.WINDOWS,
                               wucd_percentiles=config.PERCENTILES,
                               var_trends=config.TRENDS):
    configurations = {}
    configurations[ConfigurationNames.window.value] = windows
    configurations[ConfigurationNames.percentile.value] = wucd_percentiles
    configurations[ConfigurationNames.trend.value] = var_trends
    return configurations


def select_designed_setting_per_log(path_to_results, resilience_scenario):
    df = pd.read_csv(path_to_results)
    # Replace the column names as needed
    columns_to_select = ['window', 'wucd', 'trend']

    # Group by 'log_name' and select unique combinations for specified columns
    unique_combinations = df.groupby('log_name')[columns_to_select].agg(lambda x: x.unique().tolist()).reset_index()

    # Create a list of lists to store the results_2_2
    settings_adj = []

    # Iterate over rows and create a list for each row
    for index, row in unique_combinations.iterrows():
        log_name = Path(config.DEFAULT_INPUT_DIR, row.tolist()[0])
        window = row.tolist()[1][0]
        percentile = row.tolist()[2]
        trend = row.tolist()[3]
        settings_adj.append([[log_name, window, percentile, trend, resilience_scenario]])

    return settings_adj


def main(path_to_log, f_perf=None, f_disr=None, f_add=None):
    all_forecast_accuracy = pd.DataFrame()
    # Set approach configurations
    configurations = set_approach_configuration()
    # Set approach input: resilience scenario and paths to logs
    # TODO: improve resilience scenario instantiation: !!! terminal input vs default input
    resilience_scenario = define_resilience_scenario(f_perf, f_disr, f_add)
    # Set approach input: paths to logs
    log_paths = paths_to_logs(path_to_log)
    # create approach arguments
    # settings = creat_settings(log_paths, configurations, resilience_scenario)
    # Load approach results_2_2 and employ optimal configurations from there
    settings = select_designed_setting_per_log('output/results_forecast_accuracy.csv', resilience_scenario)

    for setting in settings:
        forecast_accuracy = approach(setting)
        all_forecast_accuracy = pd.concat([all_forecast_accuracy, forecast_accuracy])

    save_results(all_forecast_accuracy, 'results_forecast_accuracy_baseline_AR')

    # Combine baseline and approach results_2_2
    combined_df = combine_approach_and_baseline_results('output/results_forecast_accuracy.csv', all_forecast_accuracy)

    # plot
    plot_measure_over_time(combined_df, measure='MAE')
    plot_measure_over_time(combined_df, measure='MAPE')


    return None


def combine_approach_and_baseline_results(path_to_results, baseline_forecast_accuracy):
    df_a = pd.read_csv(path_to_results)
    df_a['approach'] = 'VAR'
    df_b = baseline_forecast_accuracy.copy(deep=True)
    df_b['approach'] = 'AR'

    columns_scope = ['MAE', 'MSE', 'MAPE', 'BIAS', 'Forecast Period', 'log_name', 'approach']

    merged_df = pd.concat([df_a[columns_scope], df_b[columns_scope]])

    return merged_df


def plot_measure_over_time(df, measure='MAE'):
    # Get unique log names and approaches
    log_names = df['log_name'].unique()
    approaches = df['approach'].unique()

    # Set up the plot with subplots
    num_rows = len(log_names)
    num_cols = len(approaches)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 10), sharey=True)

    # Iterate over each log_name and approach to create subplots
    for i, log_name in enumerate(log_names):
        for j, approach in enumerate(approaches):
            # Filter the dataframe for the specific log_name and approach
            log_approach_df = df[(df['log_name'] == log_name) & (df['approach'] == approach)]

            # Plot the measure over 'Forecast Period' in the corresponding subplot
            axes[i, j].plot(log_approach_df['Forecast Period'], log_approach_df[measure], label=approach)
            axes[i, j].set_title(f'{log_name} - {approach}')
            axes[i, j].set_xlabel('Forecast Period')
            axes[i, j].set_ylabel(measure)
            axes[i, j].legend()

    # Adjust layout and show the plot
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()

    # Parse arguments
    path_to_log, f_perf, f_disr, f_add = util.parse_arguments()
    # Call the main function with the collected arguments
    main(path_to_log, f_perf='lead_time', f_disr={}, f_add={})
    # analysis_of_disruptions(path_to_log, f_kpi, f_disr, f_add)
    timing.report()
    # Close the program
    sys.exit()
