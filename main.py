# This main script employs approach steps on the event logs stored in the "input" folder.

import sys
import pandas as pd
from statsmodels.tsa.api import VAR
from itertools import product
from packages import utilities as util
from packages import configurations as config
from packages.diagnostics import model_diagnostics
from packages import visualization as visual
from packages import forecast_evaluation as forecast
from packages.axillary_classes import ConfigurationNames, ResilienceScenarioSets, Diagnostics
from packages.impulse_response_analysis import resilience_analysis_standard
from packages.feature_calc import EventLogClass

from packages.utilities import creat_settings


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
        log_object.log = None
        util.save_log_object_to_interim_folder(log_object, log_path, window, resilience_scenario)

    return log_object


def fit_VAR_models(log_object, data_clean, resilience_scenario, percentiles, trends, model_id, data_split, only_base_feature):
    all_diagnostics = pd.DataFrame()
    all_models = []

    for percentile in percentiles:
        data = util.remove_workup_and_cool_down_phases(data_clean, q_level=percentile)

        #visual.plot_process_features_and_disruption_thresholds(data, log_object.log_name, log_object.step_freq, percentile, significance=0)
        #continue

        # Simple one-time split:
        data_clean_train, data_clean_test = util.split_data(data, split_par=data_split)
        #tscv = TimeSeriesSplit(n_splits=5)
        #for train_index, test_index in tscv.split(data):
        #    data_clean_train = data.iloc[train_index]
        #    data_clean_test = data.iloc[test_index]
        disruptions = util.detect_actual_disruption(data, resilience_scenario)
        scope_features = util.generate_feature_combinations(resilience_scenario, only_base=only_base_feature)
        for feature_combi_init in scope_features:
            feature_combi = [feature for feature in feature_combi_init if feature in data_clean_train.columns]
            if log_object.kpi not in feature_combi or len(feature_combi) < 2:
                continue
            data_clean_train_temp = data_clean_train[feature_combi]
            for trend in trends:
                try:
                    model_fitted = VAR(data_clean_train_temp).fit(ic='aic', verbose=False, trend=trend)
                    model_id += 1
                    all_models.append([model_id, model_fitted, disruptions, data_clean_train, data_clean_test])
                    diagnostics = model_diagnostics(log_object, model_fitted, trend, percentile, model_id)
                    all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
                except:
                    print(f"Cannot fit a VAR model for '{log_object.log_name}:"
                          f" {log_object.step_freq}, {trend}, {percentile}, {feature_combi}")

    return all_diagnostics, all_models, model_id




def approach(settings, resilience_scenario):
    all_diagnostics = pd.DataFrame()
    all_models = []
    model_id = 0

    for setting in settings:
        # Extract settings
        log_path, window, percentiles, trends, data_split, exp_smoothing, only_base_feature = setting
        # Calculated time series for all features in the resilience scenario
        data_object = calculate_time_series(log_path, window, resilience_scenario)
        #data_object.kpi = next(iter(resilience_scenario['kpi']))

        all_values = [value for inner_dict in resilience_scenario.values() for value in inner_dict]
        data_object.metrics_df = data_object.metrics_df[all_values]

        # Clean-up data
        data_clean = util.data_clean_up(data_object.metrics_df)
        # Apply time series smoothing
        data_clean_smoothed = util.data_smoothing(data_clean, alpha=exp_smoothing)
        #visual.plot_process_features_and_disruption_thresholds(data_clean_smoothed, data_object.log_name, data_object.step_freq)

        # Fit VAR models
        diagnostics, models, model_id = fit_VAR_models(data_object, data_clean_smoothed, resilience_scenario, percentiles, trends, model_id, data_split, only_base_feature)
        all_models.extend(models)
        all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)

    # Models' adequacy check
    all_diagnostics, adequate_model_found = model_adequacy_check(all_diagnostics)

    forecast_accuracy = pd.DataFrame()
    irf_results = pd.DataFrame()
    if adequate_model_found:
        # Optimal model selection based on the AIC
        all_diagnostics = optimal_model_selection(all_diagnostics)
        # Forecast accuracy
        forecast_accuracy = forecast.accuracy_analysis(all_diagnostics, all_models)
        # TODO: pass the optimal model indicator to the irf_results df
        # Default Impulse-Response Analysis
        irf_results = resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models)
    else:
        #visual.plot_process_features_and_disruption_thresholds(data_object.data_df, data_object.log_name, data_object.step_freq)
        print(f"No adequate model found for {settings[0][0]}")

    # # Conduct IRF for resilience analysis
    # if opt_model_found:
    #     # Default Impulse-Response Analysis
    #     irf_results = resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models)
    #     # Default Data-based Impulse-Response Analysis
    #     ir_predicted = resilience_analysis_disruption(resilience_scenario, all_diagnostics, all_models)
    #     ir_actual = get_actual_response(resilience_scenario, all_diagnostics, all_models)
    #     evaluation = accuracy_comparison(ir_predicted, ir_actual, all_diagnostics, all_models, resilience_scenario)
    #     evaluation_mae_df = calculate_mae(evaluation, log_path)
    # else:
    #     irf_results = pd.DataFrame()
    #     evaluation_mae_df = pd.DataFrame()
    #     forecast_accuracy = pd.DataFrame()
    # Todo: maybe it makes sense to integrate the output into one file?

    return all_diagnostics, forecast_accuracy, irf_results


def paths_to_logs(path_to_log):
    # Check if path_to_log is provided
    if path_to_log is None:
        log_paths = util.load_event_log_names_new()
    else:
        log_paths = [path_to_log]
    return log_paths


def define_resilience_scenario(f_performance, f_disruption, f_additional):
    f_kpi = util.process_argument(f_performance, default=config.f_performance)
    f_disr = util.process_argument(f_disruption, default=config.f_disruption)
    f_add = util.process_argument(f_additional, default=config.f_additional)
    resilience_scenario = {ResilienceScenarioSets.kpi.value: f_kpi,
                           ResilienceScenarioSets.f_disruptions.value: f_disr,
                           ResilienceScenarioSets.f_additionals.value: f_add}

    return resilience_scenario


def set_approach_configuration(windows=config.WINDOWS,
                               wucd_percentiles=config.PERCENTILES,
                               var_trends=config.TRENDS):
    configurations = {}
    configurations[ConfigurationNames.window.value] = windows
    configurations[ConfigurationNames.percentile.value] = wucd_percentiles
    configurations[ConfigurationNames.trend.value] = var_trends
    return configurations


def add_approach_config_parameters(df, eval_config):
    data_split, exp_smoothing, only_base_feature = eval_config
    df[ConfigurationNames.data_split.value] = data_split
    df[ConfigurationNames.exp_smoothing.value] = exp_smoothing
    df[ConfigurationNames.only_base_feature.value] = only_base_feature
    return df


def main(path_to_log=None, f_perf=None, f_disr=None, f_add=None, eval_configs=None):


    all_diagnostics, all_forecast_accuracy, all_irf_results = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Set approach configurations
    configurations = set_approach_configuration()
    # Set approach input: resilience scenario and paths to logs
    resilience_scenario = define_resilience_scenario(f_perf, f_disr, f_add)
    # Set approach input: paths to logs
    log_paths = paths_to_logs(path_to_log)
    # create approach arguments
    all_settings = creat_settings(log_paths, configurations, eval_configs)

    for settings in all_settings:

        diagnostics, forecast_accuracy, irf_results = approach(settings, resilience_scenario)

        all_diagnostics = pd.concat([all_diagnostics, diagnostics])
        all_forecast_accuracy = pd.concat([all_forecast_accuracy, forecast_accuracy])
        all_irf_results = pd.concat([all_irf_results, irf_results])

    return all_diagnostics, all_forecast_accuracy, all_irf_results


def multi_processing():
    # TODO: write a function for multiprocessing
    return None


def analysis_of_disruptions(path_to_log, f_perf, f_disr, f_add):
    # Set approach configurations
    configurations = set_approach_configuration()
    # Set approach input: resilience scenario and paths to logs
    resilience_scenario = define_resilience_scenario(f_perf, f_disr, f_add)
    # Set approach input: paths to logs
    log_paths = paths_to_logs(path_to_log)
    # create approach arguments
    settings = creat_settings(log_paths, configurations, resilience_scenario)

    for setting in settings:
        # Extract settings
        log_path, window, percentiles, trends, resilience_scenario = setting
        # Calculated time series for all features in the resilience scenario
        data_object = calculate_time_series(log_path, window, resilience_scenario)
        # Clean-up data
        data_clean = util.data_clean_up(data_object.metrics_df)
        for percentile in percentiles:
            data = util.remove_workup_and_cool_down_phases(data_clean, q_level=percentile)
            #data_clean_train, data_clean_test = util.split_data(data_object, data)
            #disruptions = util.detect_actual_disruption(data)
            visual.plot_process_features_and_disruption_thresholds(data, log_path, window, percentile, significance=2)
        #visual.plot_process_features(data_clean)
        #visual.plot_process_features(data_clean)

    return None


def calc_interim_data():

    # Parse arguments
    path_to_log, f_perf, f_disr, f_add = util.parse_arguments()

    # Set approach configurations
    configurations = set_approach_configuration()
    # Set approach input: resilience scenario and paths to logs
    resilience_scenario = define_resilience_scenario(f_perf, f_disr, f_add)
    # Set approach input: paths to logs
    log_paths = paths_to_logs(path_to_log)
    # create approach arguments
    all_settings = creat_settings(log_paths, configurations)
    # Extract settings
    for settings in all_settings:
        for setting in settings:
            log_path = setting[0]
            window = setting[1]
            file_path = util.create_path_to_interim_file(log_path, window, resilience_scenario)
            if not file_path.exists():
                print(file_path)
                # Calculated time series for all features in the resilience scenario
                data_object = calculate_time_series(log_path, window, resilience_scenario)


if __name__ == "__main__":

    # Timing: start
    timing = util.ExecutionTiming()

    #calc_interim_data()


    # Parse arguments
    path_to_log, f_kpi, f_disr, f_add = util.parse_arguments()
    # Call the main function with the collected arguments
    data_splits = [0.6, 0.7, 0.8]
    exp_smoothings = [0.6, 0.7, 0.8, 0.9, 1.0]
    only_base_features = [True, False]
    eval_configs = list(product(data_splits, exp_smoothings, only_base_features))

    all_diagnostics, all_forecast_accuracy, all_irf_results = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    for eval_config in eval_configs:
        diagnostics, forecast_accuracy, irf_results = main(path_to_log, f_kpi, f_disr, f_add, eval_config)

        diagnostics = add_approach_config_parameters(diagnostics, eval_config)
        forecast_accuracy = add_approach_config_parameters(forecast_accuracy, eval_config)
        irf_results = add_approach_config_parameters(irf_results, eval_config)

        all_diagnostics = pd.concat([all_diagnostics, diagnostics])
        all_forecast_accuracy = pd.concat([all_forecast_accuracy, forecast_accuracy])
        all_irf_results = pd.concat([all_irf_results, irf_results])
        save_results(all_diagnostics, 'results_diagnostics')
        save_results(all_forecast_accuracy, 'results_forecast_accuracy')
        save_results(all_irf_results, 'results_ir_analysis')
    timing.report()
    # Close the program
    sys.exit()



