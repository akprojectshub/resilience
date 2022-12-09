# This main script employs main approach steps from the paper on the event logs stored in the "input" folder.
# The evaluation are saved to the "output" folder.
# The interim calculations are saved to the "interim" folder.

import sys
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
from tqdm import tqdm
from packages import utilities as util, visualization as visual
from packages import configuration as config, modeling as modeling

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

def experiment_2_most_common_case_type_selection(data_clean):
    feature_relevant = data_clean.columns.to_list()
    if config.EXPERIMENT == 2:
        M_ID = log_name[-5]
        feature_relevant = config.EXPERIMENT_2_case_types[M_ID]
        feature_relevant.append(config.KPI)
    else:
        pass

    return feature_relevant

def model_collection_generation(all_models, all_diagnostics):

    print()
    print('_' * 80)
    print(f"Log in progress: '{log_name}, window: {window}")

    # A.1 STEPs: DATA LOADING and TIME SERIES generation (or load existing interim calculations to save time)
    data_initial = util.load_data(log_path, log_name)
    # visual.plot_time_series(data_initial, '1 Process features initial')
    data_clean = util.data_clean_up(data_initial)
    # visual.plot_time_series(data_initial, '2 Process features after clean-up')

    # Select relevant data
    feature_relevant = experiment_2_most_common_case_type_selection(data_clean)
    data_clean = data_clean[feature_relevant]

    # After windowing, particula time period can be considered
    if config.TIMEFRAMING:
        start = config.TIMEFRAMING['start']
        end = config.TIMEFRAMING['end']
        data_clean = data_clean.loc[(data_clean.index >= start) & (data_clean.index <= end)]

    for percentile in config.PERCENTILES:
        config.PERCENTILE = percentile
        # A.2. STEP: WARM-UP AND COOL-DOWN PHASE DETECTION
        data = util.wucd_detection_phase(data_clean, q_level=config.PERCENTILE)
        #visual.plot_time_series(data, '3 Process features after wucd detection')

        if len(data) <= 4:
            print(f"Error {log_name}: the data length is too short: only {len(data)} periods")
            continue

        # B STEP: STATISTICAL MODELING
        features = list(data.columns)
        scope_features = util.calc_feature_combination_pairs(features, option = False)
        for columns in scope_features:
            data_temp = data[columns]
            for trend in config.TRENDS:
                try:
                    # Model fitting
                    model = VAR(data_temp)
                    model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
                    diagnostics = modeling.model_diagnostics(model_fitted, trend, percentile, data_temp)
                    all_models.append(model_fitted)
                    all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
                except:
                    print(f"Cannot fit a VAR model for '{log_name}: {window}, {trend}, {percentile}, {columns}")
                    print('#' * 80)
                    continue

    return all_models, all_diagnostics

def model_adequacy_check():

    # check model adequacy and accept or reject it
    for i, row in all_diagnostics.iterrows():
        if row['is_stable'] is True and row['test_whiteness'] == 'fail to reject H_0':
            all_diagnostics.loc[i, 'model_accepted'] = 'yes'
        else:
            all_diagnostics.loc[i, 'model_accepted'] = 'no'

    return None

def optimal_model_selection():

    #if config.EXPERIMENT == 1:



    all_diagnostics['optimal'] = 'no'
    metric_name = ', '.join(str(x) for x in list(config.RESILIENCE_SCENARIO.copy().keys()))

    scope = all_diagnostics[
        (all_diagnostics['model_accepted'] == 'yes') &
        (all_diagnostics['features_model_name'] == str(metric_name))]
    optimal_model_index = scope.groupby(['log_name']).aic.idxmin()
    all_diagnostics.loc[optimal_model_index.values, ['optimal']] = 'yes'

    # if optimal_model_index:
    #     all_diagnostics.loc[optimal_model_index.values, ['optimal']] = 'yes'
    #     #other_indices = [x for x in  scope.index.values if x not in optimal_model_index.values]
    # else:
    #     print("Optimal model could not be selected for the initial combination of performance and disruption features")

    return None

def irf_resilience_analysis(forecast_horizon: float = 0.5,  tol_deviation: float = 0.01):
    data_with_resilience_results = pd.DataFrame()
    relevant_index = all_diagnostics[all_diagnostics.model_accepted == 'yes'].index
    for index in tqdm(relevant_index, leave=False, desc='Impulse-response analysis in progress'):
        model = all_models[index]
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
        data_row = all_diagnostics.iloc[index].copy(deep=True)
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

            data_row['setting_id'] = index
            data_with_resilience_results = pd.concat([data_with_resilience_results, data_row], axis=1)

        #print(data_row)

        # fig = irf_results.plot(response=config.KPI, figsize=(10, 10), plot_stderr=True)
        # fig.savefig(f"{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_irf_plot.pdf", format='pdf')
        # if config.PLOTTING == 'on':
        #     plt.show()
        # else:
        #     plt.close()

    return data_with_resilience_results.transpose()


def save_results():

    if config.EXPERIMENT == 1:
        irf_results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_1_resilience_raw.csv', index=False)
        #all_diagnostics.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_1_resilience_diagnostics.csv', index=False)
    elif config.EXPERIMENT == 2:
        irf_results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_2_resilience_raw.csv', index=False)
        #all_diagnostics.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_2_resilience_diagnostics.csv', index=False)
    else:
        irf_results.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/results_resilience.csv', index=False)
        #all_diagnostics.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/results_diagnostics.csv', index=False)
    return None

if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()
    # Define main output variables
    all_diagnostics = pd.DataFrame()
    all_models = []
    # Run for each event log
    list_of_event_logs = util.load_event_log_names()
    for log_name, log_path in list_of_event_logs.items():
        config.FILE_NAME = log_name[:-4]
        config_setup(experiment=config.EXPERIMENT)
        # Run for each window option
        for window in tqdm(config.WINDOWS, leave=False):
            config.WINDOW = window
            # Create collection of models and diagnostics
            all_models, all_diagnostics = model_collection_generation(all_models, all_diagnostics)
    # Models' adequacy check
    model_adequacy_check()
    # Optimal model selection
    optimal_model_selection()
    # Conduct IRF for resilience analysis
    irf_results = irf_resilience_analysis()

    save_results()
    timing.report()
    # Close the program
    sys.exit()
