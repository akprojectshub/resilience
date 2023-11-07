# This main script employs approach steps on the event logs stored in the "input" folder.

import sys
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
from tqdm import tqdm
from packages import utilities as util
from packages import visualization as visual
from packages import configurations as config, diagnostics as modeling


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
    metric_name = ', '.join(str(x) for x in list(config.RESILIENCE_SCENARIO.copy().keys()))
    scope = all_diagnostics[
        (all_diagnostics['model_accepted'] == 'yes') &
        (all_diagnostics['features_model_name'] == str(metric_name))]
    optimal_model_index = scope.groupby(['log_name']).aic.idxmin()
    all_diagnostics.loc[optimal_model_index.values, ['optimal']] = 'yes'

    return all_diagnostics


def irf_resilience_analysis(all_diagnostics, all_models, forecast_horizon: float = 0.5, tol_deviation: float = 0.01):
    data_with_resilience_results = pd.DataFrame()
    relevant_index = all_diagnostics[all_diagnostics.model_accepted == 'yes'].model_id.to_list()
    # TODO: make sure that for each KPI we check the IRA results
    for model_id_value in tqdm(relevant_index, leave=False, desc='Impulse-response analysis in progress'):
        model_id = [i for i, item in enumerate(all_models) if item[0] == model_id_value][0]
        model = all_models[model_id][1]
        horizon_max = int(round(model.nobs * forecast_horizon, 0))
        try:
            irf_results_local = model.irf(horizon_max)
        except:
            print("IRAnalysis failed")
            continue
        kpi_index = irf_results_local.model.names.index(config.KPI)
        # Define the shock size (one standard deviation)
        shocks = np.sqrt(np.diag(model.sigma_u)) * 2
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
        #data_row = all_diagnostics.iloc[model_id_value].copy(deep=True)
        data_row = all_diagnostics[all_diagnostics.model_id == model_id_value].copy(deep=True)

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

            data_row['setting_id'] = model_id_value
            data_with_resilience_results = pd.concat([data_with_resilience_results, data_row], axis=1)

    return data_with_resilience_results.transpose()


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


def main():

    # Define main output variables
    all_diagnostics = pd.DataFrame()
    all_models = []
    all_disruptions = []
    model_id = 1

    # Run for each event log
    list_of_event_logs = util.load_event_log_names()

    # Main loop over all logs
    for log_name, log_path in list_of_event_logs.items():
        config.FILE_NAME = log_name[:-4]
        if log_name.endswith('bpic_15_municipality_5.xes'):
            config_setup(experiment=config.EXPERIMENT)
            # Run for each window option
            for window in tqdm(config.WINDOWS, leave=False):
                config.WINDOW = window
                print('_' * 80)
                print(f"Log in progress: '{log_name}, window: {window}")

                # 1.1 STEP: DATA LOADING and TIME SERIES generation
                data_initial = util.load_data(log_path, log_name)
                data_clean = util.data_clean_up(data_initial)

                # Select relevant data
                feature_relevant = experiment_2_most_common_case_type_selection(data_clean, log_name)
                data_clean = data_clean[feature_relevant]

                # After windowing, particula time period can be considered
                if config.TIMEFRAMING:
                    start = config.TIMEFRAMING['start']
                    end = config.TIMEFRAMING['end']
                    data_clean = data_clean.loc[(data_clean.index >= start) & (data_clean.index <= end)]

                # 1.2. STEP: WARM-UP AND COOL-DOWN PHASE DETECTION
                for percentile in config.PERCENTILES:
                    config.PERCENTILE = percentile
                    data = util.wucd_detection_phase(data_clean, q_level=config.PERCENTILE)
                    if len(data) <= 4:
                        print(f"Error {log_name}: the data length is too short: only {len(data)} periods")
                        continue

                    # 1.3. Step: SPLIT DATA INTO TRAIN AND TEST
                    # TODO: WIP HERE
                    data_clean_train, data_clean_test = util.split_data(data)
                    disruptions = util.detect_actual_disruption(data)

                    # 2. STEP: STATISTICAL MODELING
                    # TODO: improve feature selection process
                    features = list(data_clean_train.columns)
                    scope_features = util.calc_feature_combination_pairs(features, option=False)
                    for columns in scope_features:
                        data_clean_train_temp = data_clean_train[columns]
                        for trend in config.TRENDS:
                            try:
                                model = VAR(data_clean_train_temp)
                                model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
                                all_models.append([model_id, model_fitted, disruptions])
                                diagnostics = modeling.model_diagnostics(model_fitted, trend, percentile, model_id)
                                all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
                                model_id += 1
                            except:
                                print(
                                    f"Cannot fit a VAR model for '{log_name}: {window}, {trend}, {percentile}, {columns}")
                                print('#' * 80)
                                continue


    # Models' adequacy check
    all_diagnostics = model_adequacy_check(all_diagnostics)
    # Optimal model selection
    all_diagnostics = optimal_model_selection(all_diagnostics)
    # Conduct IRF for resilience analysis
    irf_results = irf_resilience_analysis(all_diagnostics, all_models)
    # Save results
    save_results(irf_results)

    return None





if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()
    main()
    timing.report()
    # Close the program
    sys.exit()
