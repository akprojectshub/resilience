# This main script employs approach steps on the event logs stored in the "input" folder.

import sys
import pandas as pd
from statsmodels.tsa.api import VAR
from packages import utilities as util
from packages import configurations as config
from packages.diagnostics import model_diagnostics
from sklearn.metrics import mean_absolute_error
from packages.axillary_classes import ConfigurationNames, ResilienceScenarioSets, Disruption, Diagnostics
from packages.impulse_response_analysis import resilience_analysis_standard
from packages.impulse_response_evaluation import resilience_analysis_disruption, \
    get_actual_response, calculate_mae, accuracy_comparison
from packages.feature_calc import EventLogClass


def config_setup(experiment: int = 0):
    if experiment == 1:
        import evaluation.experiment_setups.experiment_1_setup as EXP_1
        config.FEATURES_P = EXP_1.FEATURES_P
        config.FEATURES_D = EXP_1.FEATURES_D
        config.FEATURES_A = EXP_1.FEATURES_A
        config.PERCENTILES = [EXP_1.SETUP[config.FILE_NAME[-1]][0]]
        config.WINDOWS = [EXP_1.SETUP[config.FILE_NAME[-1]][1]]
        config.TRENDS = [EXP_1.SETUP[config.FILE_NAME[-1]][2]]

    elif experiment == 2:
        import evaluation.experiment_setups.experiment_2_setup as EXP_2
        config.FEATURES_P = EXP_2.FEATURES_P
        config.FEATURES_D = EXP_2.FEATURES_D
        config.FEATURES_A = EXP_2.FEATURES_A
        config.PERCENTILES = [EXP_2.SETUP[config.FILE_NAME[-1]][0]]
        config.WINDOWS = [EXP_2.SETUP[config.FILE_NAME[-1]][1]]
        config.TRENDS = [EXP_2.SETUP[config.FILE_NAME[-1]][2]]
        config.EXPERIMENT_2_case_types = EXP_2.CASE_TYPES
    else:
        print("Default approach execution")

    F_P = config.FEATURES_P
    F_D = config.FEATURES_D
    F_A = config.FEATURES_A
    config.RESILIENCE_SCENARIO = {**F_D, **F_A, **F_P}

    config.KPI = [i for i, v in config.RESILIENCE_SCENARIO.items() if v[-1] == ResilienceScenarioSets.kpi.value][0]

    return None


def experiment_2_most_common_case_type_selection(data_clean, log_name):
    feature_relevant = data_clean.columns.to_list()
    if config.EXPERIMENT == 2:
        M_ID = log_name[-5]
        feature_relevant = config.EXPERIMENT_2_case_types[M_ID]
        feature_relevant.append(config.KPI)
    else:
        pass

    return feature_relevant


def model_adequacy_check(all_diagnostics):
    # check model adequacy and accept or reject it
    for i, row in all_diagnostics.iterrows():
        if row[Diagnostics.is_stable.value] is True and row[Diagnostics.test_white.value] == 'fail to reject H_0':
            all_diagnostics.loc[i, Diagnostics.model_accepted.value] = 'yes'
        else:
            all_diagnostics.loc[i, Diagnostics.model_accepted.value] = 'no'

    return all_diagnostics


def optimal_model_selection(all_diagnostics):
    all_diagnostics[Diagnostics.model_optimal.value] = 'no'
    scope = all_diagnostics[all_diagnostics[Diagnostics.model_accepted.value] == 'yes']
    if not scope.empty:
        opt_model_found = True
        optimal_model_index = scope.aic.idxmin()
        all_diagnostics.loc[optimal_model_index, [Diagnostics.model_optimal.value]] = 'yes'
    else:
        opt_model_found = False

    return all_diagnostics, opt_model_found


#

# def get_shock_per_feature()
#    return = np.sqrt(np.diag(opt_model.sigma_u)) * 2


def save_results(irf_results):
    if config.EXPERIMENT == 1:
        irf_results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_1_resilience_raw.csv', index=False)
        # all_diagnostics.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_1_resilience_diagnostics.csv', index=False)
    elif config.EXPERIMENT == 2:
        irf_results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_2_resilience_raw.csv', index=False)
        # all_diagnostics.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_2_resilience_diagnostics.csv', index=False)
    else:
        irf_results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/results_resilience.csv', index=False)
        # all_diagnostics.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/results_diagnostics.csv', index=False)
    return None


def make_model_prediction(model_fitted, disruptions, data_clean_train, data_clean_test):
    results = []
    feature_list = [feature for feature in disruptions.keys() if feature != config.KPI]
    for feature, disruption in disruptions.items():
        if feature in feature_list and not disruption.empty:
            for time_stamp, record in disruption.iterrows():
                # get timestamp (index)
                idx = data_clean_train.index.get_indexer([time_stamp], method='nearest')[0] + 1

                # Make predictions
                lag_order = model_fitted.k_ar  # lag order of the model
                forecast_values = model_fitted.forecast(data_clean_train.values[idx - lag_order:idx], steps=1)
                forecast = pd.Series(dict(zip(data_clean_train.columns.to_list(), forecast_values[0].tolist())))
                actual = data_clean_train.iloc[idx]
                mae = mean_absolute_error([actual[config.KPI]], [forecast[config.KPI]])
                results.append([feature, record[feature], record.severity, mae])

    results_df = pd.DataFrame(results,
                              columns=[Disruption.feature.value, 'disruption', Disruption.severity.value, 'mae'])

    return results_df


def calculate_time_series(log_path, window, resilience_scenario):
    log_object = util.try_to_load_log_object(log_path, window, resilience_scenario)
    if log_object is None:
        log_object = EventLogClass(log_path, window, resilience_scenario)
        util.save_log_object_to_interim_folder(log_object, log_path, window, resilience_scenario)

    return log_object


def fit_VAR_models(log_object, data_clean, resilience_scenario, percentiles, trends):
    all_diagnostics = pd.DataFrame()
    all_models = []
    model_id = 1

    for percentile in percentiles:
        data = util.remove_workup_and_cool_down_phases(data_clean, q_level=percentile)
        data_clean_train, data_clean_test = util.split_data(log_object, data)
        disruptions = util.detect_actual_disruption(data)
        scope_features = util.generate_feature_combinations(resilience_scenario, only_base=True)
        for feature_combi in scope_features:
            data_clean_train_temp = data_clean_train[feature_combi]
            for trend in trends:
                try:
                    model = VAR(data_clean_train_temp)
                    model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
                    all_models.append([model_id, model_fitted, disruptions, data_clean_train, data_clean_test])
                    diagnostics = model_diagnostics(log_object, model_fitted, trend, percentile, model_id)
                    all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
                    model_id += 1
                except:
                    print(f"Cannot fit a VAR model for '{log_object.log_name}:"
                          f" {log_object.step_freq}, {trend}, {percentile}, {feature_combi}")
                    continue

    return all_diagnostics, all_models



def approach(setting):
    # Extract settings
    log_path, window, percentiles, trends, resilience_scenario = setting
    # Calculated time series for all features in the resilience scenario
    data_object = calculate_time_series(log_path, window, resilience_scenario)
    # Clean-up data
    data_clean = util.data_clean_up(data_object.metrics_df)
    # Fit VAR models
    all_diagnostics, all_models = fit_VAR_models(data_object, data_clean, resilience_scenario, percentiles, trends)
    # Models' adequacy check
    all_diagnostics = model_adequacy_check(all_diagnostics)
    # Optimal model selection
    all_diagnostics, opt_model_found = optimal_model_selection(all_diagnostics)
    # Conduct IRF for resilience analysis
    if opt_model_found:
        # Default Impulse-Response Analysis
        irf_results = resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models)

        # Default Data-based Impulse-Response Analysis
        ir_predicted = resilience_analysis_disruption(resilience_scenario, all_diagnostics, all_models)
        ir_actual = get_actual_response(resilience_scenario, all_diagnostics, all_models)
        evaluation = accuracy_comparison(ir_predicted, ir_actual, all_diagnostics, all_models, resilience_scenario)
        evaluation_mae_df = calculate_mae(evaluation, log_path)
    else:
        irf_results = pd.DataFrame()
        evaluation_mae_df = pd.DataFrame()

    return evaluation_mae_df


def paths_to_logs(path_to_log):
    # Check if path_to_log is provided
    if path_to_log is None:
        log_paths = util.load_event_log_names_new()
    else:
        log_paths = [path_to_log]
    return log_paths


def creat_settings(log_paths, configurations, resilience_scenario):
    settings = []
    for path in log_paths:
        for window in configurations[ConfigurationNames.window.value]:
            setting = [path, window,
                       configurations[ConfigurationNames.percentile.value],
                       configurations[ConfigurationNames.trend.value],
                       resilience_scenario]
            settings.append(setting)
    return settings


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


def main(path_to_log=None, f_perf=None, f_disr=None, f_add=None):
    all_results = pd.DataFrame()

    # Set approach configurations
    configurations = set_approach_configuration()
    # Set approach input: resilience scenario and paths to logs
    resilience_scenario = define_resilience_scenario(f_perf, f_disr, f_add)
    # Set approach input: paths to logs
    log_paths = paths_to_logs(path_to_log)
    # create approach arguments
    settings = creat_settings(log_paths, configurations, resilience_scenario)

    for setting in settings:
        #if setting[0].name == 'bpic_15_municipality_1.xes':
        results = approach(setting)
        all_results = pd.concat([all_results, results], ignore_index=True)

    save_results(all_results)

    return None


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
            data_clean_train, data_clean_test = util.split_data(data_object, data)
            disruptions = util.detect_actual_disruption(data)
            visual.plot_process_features_and_disruption_thresholds(data, log_path, window, percentile, significance=2)
        #visual.plot_process_features(data_clean)
        #visual.plot_process_features(data_clean)

    return None


if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()

    # Parse arguments
    path_to_log, f_kpi, f_disr, f_add = util.parse_arguments()
    # Call the main function with the collected arguments
    main(path_to_log, f_kpi, f_disr, f_add)

    timing.report()
    # Close the program
    sys.exit()



