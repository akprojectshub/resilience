# This main script employs approach steps on the event logs stored in the "input" folder.

import sys
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
from tqdm import tqdm
from packages import utilities as util
from packages import process_features as pf
import itertools

from packages import visualization as visual
from packages import configurations as config, diagnostics as modeling
from sklearn.metrics import mean_absolute_error
from packages import feature_calc as fc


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

    # TODO: check the case with several KPIs
    config.KPI = [i for i, v in config.RESILIENCE_SCENARIO.items() if v[-1] == 'kpi'][0]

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


# def model_collection_generation(all_models, all_diagnostics):
#     print()
#
#     # 1.2. STEP: WARM-UP AND COOL-DOWN PHASE DETECTION
#     for percentile in config.PERCENTILES:
#         config.PERCENTILE = percentile
#         data = util.wucd_detection_phase(data_clean, q_level=config.PERCENTILE)
#         # TODO: data length condition
#         if len(data) <= 4:
#             print(f"Error {log_name}: the data length is too short: only {len(data)} periods")
#             continue
#
#         # 1.3. Step: SPLIT DATA INTO TRAIN AND TEST
#         # TODO: WIP HERE
#         data_clean_train, data_clean_test = util.split_data(data)
#         disruptions = util.detect_actual_disruption(data)
#         all_disruptions.append([disruptions, percentile])
#
#         # 2. STEP: STATISTICAL MODELING
#         # TODO: improve feature selection process
#         features = list(data_clean_train.columns)
#         scope_features = util.calc_feature_combination_pairs(features, option=False)
#         for columns in scope_features:
#             data_clean_train_temp = data_clean_train[columns]
#             for trend in config.TRENDS:
#                 try:
#                     model = VAR(data_clean_train_temp)
#                     model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
#                     all_models.append([model_fitted, disruptions, percentile])
#                     diagnostics = modeling.model_diagnostics(model_fitted, trend, percentile)
#                     all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
#
#                 except:
#                     print(f"Cannot fit a VAR model for '{log_name}: {window}, {trend}, {percentile}, {columns}")
#                     print('#' * 80)
#                     continue
#
#     return all_models, all_diagnostics


def model_adequacy_check(all_diagnostics):
    # check model adequacy and accept or reject it
    for i, row in all_diagnostics.iterrows():
        if row['is_stable'] is True and row['test_whiteness'] == 'fail to reject H_0':
            all_diagnostics.loc[i, 'model_accepted'] = 'yes'
        else:
            all_diagnostics.loc[i, 'model_accepted'] = 'no'

    return all_diagnostics


def optimal_model_selection(all_diagnostics):

    all_diagnostics['optimal'] = 'no'
    scope = all_diagnostics[all_diagnostics['model_accepted'] == 'yes']
    #metric_name = ', '.join(str(x) for x in list(config.RESILIENCE_SCENARIO.copy().keys()))
    # scope = all_diagnostics[
    #     (all_diagnostics['model_accepted'] == 'yes') &
    #     (all_diagnostics['features_model_name'] == str(metric_name))]
    #optimal_model_index = scope.groupby(['log_name']).aic.idxmin()
    optimal_model_index = scope.aic.idxmin()
    all_diagnostics.loc[optimal_model_index, ['optimal']] = 'yes'

    return all_diagnostics


def irf_resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models, forecast_horizon: float = 0.5, tol_deviation: float = 0.01):

    data_with_resilience_results = pd.DataFrame()

    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    opt_model = [item[1] for item in all_models if item[0] == opt_model_id[0]][0]
    disruption_dict = [item[2] for item in all_models if item[0] == opt_model_id[0]]
    kpi = list(resilience_scenario['kpi'])[0]

    # Define prediction horizon
    horizon_max = int(round(opt_model.nobs * forecast_horizon, 0))
    try:
        irf_results_local = opt_model.irf(horizon_max)
    except:
        return print("IRAnalysis failed!")

    kpi_index = irf_results_local.model.names.index(kpi)
    # Define the shock size (two standard deviation)
    shocks = np.sqrt(np.diag(opt_model.sigma_u)) * 2
    # Define KPI deviation tolerance level
    tol_level = tol_deviation * shocks[kpi_index]

    # Extract values with an effect on the KPI
    values_scaled = pd.DataFrame()
    for feature_index, feature in enumerate(irf_results_local.model.names):
        temp = pd.DataFrame()
        for horizon_h, values in enumerate(irf_results_local.irfs):
            if feature_index != kpi_index:
                selected_value = values[kpi_index][feature_index]
                selected_value = shocks[feature_index] * selected_value
                selected_value_df = pd.DataFrame(selected_value, index=[feature], columns=[horizon_h])
                temp = pd.concat([temp, selected_value_df], axis=1)
        values_scaled = pd.concat([values_scaled, temp], axis=0)

    # Get the row data
    data_row = opt_model_diagnostics.copy(deep=True)

    for feature_name, values in values_scaled.iterrows():
        feature_index = irf_results_local.model.names.index(feature_name)
        values_over_tol_level = [h for h, v in enumerate(values) if v > tol_level]
        data_row['tol_deviation'] = tol_deviation
        data_row['tol_level'] = round(tol_level, 4)
        data_row['impulse_factor'] = feature_name
        if values_over_tol_level:
            data_row['impact_delay'] = values_over_tol_level[0]
            data_row['impact_max'] = np.max(values[values_over_tol_level])
            data_row['impact_recovery_moment'] = values_over_tol_level[-1]
            data_row['impact_recovery'] = data_row['impact_recovery_moment'] - data_row['impact_delay'] + 1
            data_row['cum_effect'] = values[values_over_tol_level].cumsum().iloc[-1]
            data_row['scale_factor'] = shocks[feature_index]
        else:
            data_row['impact_delay'] = 0
            data_row['impact_max'] = np.max(values)
            data_row['impact_recovery_moment'] = 0
            data_row['impact_recovery'] = 0
            data_row['cum_effect'] = 0
            data_row['scale_factor'] = shocks[feature_index]

        data_with_resilience_results = pd.concat([data_with_resilience_results, data_row])

    return data_with_resilience_results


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

    print()
    results = []
    feature_list = [feature for feature in disruptions.keys() if feature != config.KPI]
    for feature, disruption in disruptions.items():
        if feature in feature_list and not disruption.empty:
            for time_stamp, record in disruption.iterrows():

                # get timestamp (index)
                idx = data_clean_train.index.get_indexer([time_stamp], method='nearest')[0] + 1

                # Make predictions
                lag_order = model_fitted.k_ar  # lag order of the model
                forecast_values = model_fitted.forecast(data_clean_train.values[idx-lag_order:idx], steps=1)
                forecast = pd.Series(dict(zip(data_clean_train.columns.to_list(), forecast_values[0].tolist())))
                actual = data_clean_train.iloc[idx]
                mae = mean_absolute_error([actual[config.KPI]], [forecast[config.KPI]])
                results.append([feature, record[feature], record.severity, mae])

    results_df = pd.DataFrame(results, columns=['feature', 'disruption', 'severity', 'mae'])

    return results_df



def accuracy_comparison(all_models, all_diagnostics, data_clean_train, data_clean_test):

    print()
    # Select optimal model and its configurations
    optimal_model_diagnostic = all_diagnostics.loc[all_diagnostics.optimal == 'yes']
    model_id_optimal = optimal_model_diagnostic.model_id.iloc[0]

    # Select fitted model and disruption
    selectect_info = [item for item in all_models if item[0] == model_id_optimal]
    model_fitted = selectect_info[0][1]
    disruptions = selectect_info[0][2]

    # Impact calculation for each disruption in a feature
    prediction = make_model_prediction(model_fitted, disruptions, data_clean_train, data_clean_test)


    # Make prediction

    # Compare prediction and actual value

    return #accuracy_analysis






def calculate_time_series(log_path, window, resilience_scenario):

    log_object = util.try_to_load_log_object(log_path, window, resilience_scenario)
    if log_object is None:
        log_object = fc.EventLogClass(log_path, window, resilience_scenario)
        util.save_log_object_to_interim_folder(log_object, log_path, window, resilience_scenario)

    return log_object


def approach(log_path, resilience_scenario, configurations):

    all_diagnostics = pd.DataFrame()
    all_models = []
    model_id = 1

    for window in tqdm(configurations[config.WINDOW_NAME]):
        log_object = calculate_time_series(log_path, window, resilience_scenario)
        #continue
        data_clean = util.data_clean_up(log_object.metrics_df)
        for percentile in config.PERCENTILES:
            data = util.wucd_detection_phase(log_object, data_clean, q_level=config.PERCENTILE)
            if len(data) <= 4:
                print(f"Error {log_path.name}: the data length is too short: only {len(data)} periods")
                continue
            # SPLIT DATA INTO TRAIN AND TEST
            data_clean_train, data_clean_test = util.split_data(log_object, data)
            disruptions = util.detect_actual_disruption(data)
            scope_features = util.generate_feature_combinations(resilience_scenario, only_base =True)
            for feature_combi in scope_features:
                data_clean_train_temp = data_clean_train[feature_combi]
                for trend in config.TRENDS:
                    try:
                        model = VAR(data_clean_train_temp)
                        model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
                        all_models.append([model_id, model_fitted, disruptions])
                        diagnostics = modeling.model_diagnostics(log_object, model_fitted, trend, percentile, model_id)
                        all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
                        model_id += 1
                    except:
                        print(
                            f"Cannot fit a VAR model for '{log_path.name}: {window}, {trend}, {percentile}, {feature_combi}")
                        print('#' * 80)
                        continue

    # Models' adequacy check
    all_diagnostics = model_adequacy_check(all_diagnostics)
    # Optimal model selection
    all_diagnostics = optimal_model_selection(all_diagnostics)

    # Conducted prediction vs. actual comparison
    #accuracy_analysis = accuracy_comparison(all_models, all_diagnostics, data_clean_train, data_clean_test)


    # Conduct IRF for resilience analysis
    irf_results = irf_resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models)

    # Save results
    #save_results(irf_results)


    return irf_results



# def main():
#
#     # Define main output variables
#     all_diagnostics = pd.DataFrame()
#     all_models = []
#     all_disruptions = []
#     model_id = 1
#
#     # Run for each event log
#     list_of_event_logs = util.load_event_log_names()
#
#     # Main loop over all logs
#     for log_name, log_path in list_of_event_logs.items():
#         config.FILE_NAME = log_name[:-4]
#         if log_name.endswith('bpic_15_municipality_5.xes'):
#             config_setup(experiment=config.EXPERIMENT)
#             # Run for each window option
#             for window in tqdm(config.WINDOWS, leave=False):
#                 config.WINDOW = window
#                 print('_' * 80)
#                 print(f"Log in progress: '{log_name}, window: {window}")
#
#                 # 1.1 STEP: DATA LOADING and TIME SERIES generation
#                 data_initial = util.load_data(log_path, log_name)
#                 data_clean = util.data_clean_up(data_initial)
#
#                 # Select relevant data
#                 feature_relevant = experiment_2_most_common_case_type_selection(data_clean, log_name)
#                 data_clean = data_clean[feature_relevant]
#
#                 # After windowing, particula time period can be considered
#                 if config.TIMEFRAMING:
#                     start = config.TIMEFRAMING['start']
#                     end = config.TIMEFRAMING['end']
#                     data_clean = data_clean.loc[(data_clean.index >= start) & (data_clean.index <= end)]
#
#                 # 1.2. STEP: WARM-UP AND COOL-DOWN PHASE DETECTION
#                 for percentile in config.PERCENTILES:
#                     config.PERCENTILE = percentile
#                     data = util.wucd_detection_phase(data_clean, q_level=config.PERCENTILE)
#                     if len(data) <= 4:
#                         print(f"Error {log_name}: the data length is too short: only {len(data)} periods")
#                         continue
#
#                     # 1.3. Step: SPLIT DATA INTO TRAIN AND TEST
#                     data_clean_train, data_clean_test = util.split_data(data)
#                     disruptions = util.detect_actual_disruption(data)
#
#                     # 2. STEP: STATISTICAL MODELING
#                     # TODO: improve feature selection process
#                     features = list(data_clean_train.columns)
#                     scope_features = util.calc_feature_combination_pairs(features, option=False)
#                     for columns in scope_features:
#                         data_clean_train_temp = data_clean_train[columns]
#                         for trend in config.TRENDS:
#                             try:
#                                 model = VAR(data_clean_train_temp)
#                                 model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
#                                 all_models.append([model_id, model_fitted, disruptions])
#                                 diagnostics = modeling.model_diagnostics(model_fitted, trend, percentile, model_id)
#                                 all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
#                                 model_id += 1
#                             except:
#                                 print(
#                                     f"Cannot fit a VAR model for '{log_name}: {window}, {trend}, {percentile}, {columns}")
#                                 print('#' * 80)
#                                 continue
#
#
#     # Models' adequacy check
#     all_diagnostics = model_adequacy_check(all_diagnostics)
#     # Optimal model selection
#     all_diagnostics = optimal_model_selection(all_diagnostics)
#
#     # Conducted prediction vs. actual comparison
#     accuracy_analysis = accuracy_comparison(all_models, all_diagnostics, data_clean_train, data_clean_test)
#
#
#     # Conduct IRF for resilience analysis
#     irf_results = irf_resilience_analysis_standard(all_diagnostics, all_models)
#     # Save results
#     save_results(irf_results)
#
#     return None

def define_resilience_scenario(path_to_log, f_performance, f_disruption, f_additional):
    # Check if path_to_log is provided
    if path_to_log is None:
        log_paths = util.load_event_log_names_new()
    else:
        log_paths = [path_to_log]

    f_kpi = util.process_argument(f_performance, default=config.f_performance)
    f_disr = util.process_argument(f_disruption, default=config.f_disruption)
    f_add = util.process_argument(f_additional, default=config.f_additional)
    resilience_scenario = {'kpi': f_kpi, 'f_disr': f_disr, 'f_add': f_add}


    return log_paths, resilience_scenario


def set_approach_configuration(windows=config.WINDOWS, wucd_percentiles=config.PERCENTILES, var_trends=config.TRENDS):
    configurations = {}
    configurations[config.WINDOW_NAME] = windows
    configurations[config.PERCENTILES_NAME] = wucd_percentiles
    configurations[config.TRENDS_NAME] = var_trends
    return configurations

def new_main(path_to_log=None, f_perf=None, f_disr=None, f_add=None):

    all_results = pd.DataFrame()

    # Set approach input
    log_paths, resilience_scenario = define_resilience_scenario(path_to_log, f_perf, f_disr, f_add)
    # Set approach configurations
    configurations = set_approach_configuration(windows=['W', 'SM'])

    for log_path in log_paths:
        if log_path.name == 'bpic_15_municipality_1.xes' or log_path.name == 'bpic_15_municipality_2.xes':
            results = approach(log_path, resilience_scenario, configurations)
            all_results = pd.concat([all_results, results], ignore_index=True)

    save_results(all_results)

    return None


def multi_processing():

    # TODO: write a function for multiprocessing
    return None

if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()

    # Parse arguments
    path_to_log, f_kpi, f_disr, f_add = util.parse_arguments()
    # Call the main function with the collected arguments
    new_main(path_to_log, f_kpi, f_disr, f_add)

    timing.report()
    # Close the program
    sys.exit()
