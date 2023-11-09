# This main script employs approach steps on the event logs stored in the "input" folder.

import sys
import pandas as pd
import numpy as np
from statsmodels.tsa.api import VAR
from tqdm import tqdm
from packages import utilities as util
from packages import configurations as config, diagnostics as modeling
from sklearn.metrics import mean_absolute_error
from packages import feature_calc as fc
from packages.axillary_classes import ConfigurationNames, ResilienceScenarioSets, Disruption, Diagnostics, IRAfields, SuffixEvaluation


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


def get_detected_disruptions(all_diagnostics, all_models, resilience_scenario):
    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    disruption_df = [item[2] for item in all_models if item[0] == opt_model_id[0]][0]
    kpi = list(resilience_scenario[ResilienceScenarioSets.kpi.value])[0]
    disruption_df = disruption_df[disruption_df[Disruption.feature.value] != kpi]

    return disruption_df


def irf_resilience_analysis_disruption(resilience_scenario, all_diagnostics, all_models, forecast_horizon: float = 0.5,
                                       tol_level: float = 0.01):
    # TODO what is the right forecast horizon

    opt_model = get_opt_model(all_diagnostics, all_models)
    forecast_horizon_max = int(round(opt_model.nobs * forecast_horizon, 0))
    opt_irf = get_irf_analysis(opt_model, forecast_horizon_max)
    irf_values = get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario)
    feature_impulse_shocks = set_feature_impulse_shocks(opt_model)
    tol_deviation = get_tolerated_kpi_deviation(feature_impulse_shocks, resilience_scenario, tol_level)
    disruption_df = get_detected_disruptions(all_diagnostics, all_models, resilience_scenario)
    irf_values_scaled = rescale_response_values_disruption_based(irf_values, feature_impulse_shocks, disruption_df)
    resilience_measures = get_resilience_measure(irf_values_scaled, tol_deviation, resilience_scenario)
    report = create_irf_report(resilience_measures, all_diagnostics, tol_level)

    return report


def create_irf_report(resilience_measures, all_diagnostics, tol_level):
    report = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    report[IRAfields.tol_level.value] = tol_level

    result = pd.DataFrame()
    for index, values in resilience_measures.iterrows():
        report_copy = report.copy(deep=True)
        for column_name, value in values.items():
            report_copy.loc[:, column_name] = value
        result = pd.concat([result, report_copy])

    return result


def get_tolerated_kpi_deviation(feature_impulse_shocks, resilience_scenario, tol_level):
    kpi = list(resilience_scenario[ResilienceScenarioSets.kpi.value])[0]
    tol_deviation = tol_level * feature_impulse_shocks[kpi]
    return tol_deviation


#

# def get_shock_per_feature()
#    return = np.sqrt(np.diag(opt_model.sigma_u)) * 2


def get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario):
    result = pd.DataFrame()

    kpi = \
    [feature for feature in opt_irf.model.names if feature in resilience_scenario[ResilienceScenarioSets.kpi.value]][0]
    kpi_index = opt_irf.model.names.index(kpi)

    for feature_index, feature in enumerate(opt_irf.model.names):
        if feature != kpi:
            temp = pd.DataFrame()
            for horizon_h, response_values in enumerate(opt_irf.irfs):
                response_values_selected = response_values[kpi_index][feature_index]
                selected_value_df = pd.DataFrame(response_values_selected, index=[feature], columns=[horizon_h])
                temp = pd.concat([temp, selected_value_df], axis=1)

            result = pd.concat([result, temp], axis=0)

    return result


def get_opt_model(all_diagnostics, all_models):
    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    opt_model = [item[1] for item in all_models if item[0] == opt_model_id[0]][0]
    return opt_model


def get_irf_analysis(opt_model, forecast_horizon):
    try:
        irf_results_local = opt_model.irf(forecast_horizon)
        return irf_results_local
    except:
        return print("IRAnalysis failed!")


def rescale_response_values_disruption_based(irf_values, feature_impulse_shocks, disruption_df):
    irf_values_scaled = pd.DataFrame()
    for feature, disruptions in disruption_df.groupby(Disruption.feature.value):
        for disruption_moment, disruption_record in disruptions.iterrows():
            standard_deviation = feature_impulse_shocks[feature]
            severity = disruption_record[Disruption.severity.value]
            shock = standard_deviation * severity
            # TODO: decide how to set irf values: with or without avg. values
            # mean_value = disruption_record[Disruption.feature_mean.value]
            # irf_values_rescaled = irf_values.loc[feature] * shock + mean_value
            irf_values_rescaled = irf_values.loc[feature] * shock
            irf_values_rescaled[Disruption.disruption_moment.value] = disruption_moment
            irf_values_scaled = pd.concat([irf_values_scaled, irf_values_rescaled], axis=1)

    irf_values_scaled = irf_values_scaled.transpose()
    irf_values_scaled = irf_values_scaled.set_index([Disruption.disruption_moment.value, irf_values_scaled.index])

    return irf_values_scaled


def rescale_response_values(irf_values, shocks):
    irf_values_scaled = pd.DataFrame()

    for feature, values in irf_values.iterrows():
        rescale_factor = shocks[feature]
        values_rescaled = values * rescale_factor
        irf_values_scaled = pd.concat([irf_values_scaled, values_rescaled], axis=1)

    irf_values_scaled = irf_values_scaled.transpose()

    return irf_values_scaled


def get_resilience_measure(irf_values_scaled, tol_deviation, resilience_scenario):
    result_df_all = pd.DataFrame()

    for feature, response_values in irf_values_scaled.iterrows():
        deviation_periods = [i for i, v in enumerate(response_values.values) if abs(v) > tol_deviation]
        if deviation_periods:
            time_to_impact = deviation_periods[0]
            recovery_moment = deviation_periods[-1]
            recovery_time = recovery_moment - time_to_impact + 1
            max_deviation_index, max_deviation_value = max(enumerate(response_values.values), key=lambda x: abs(x[1]))
            max_impact = max_deviation_value
            max_impact_moment = max_deviation_index
            cum_loss = response_values[deviation_periods].cumsum().iloc[-1]
        else:
            time_to_impact = 0
            recovery_moment = 0
            recovery_time = 0
            max_impact = 0
            max_impact_moment = 0
            cum_loss = 0

        result = {}
        result[IRAfields.tol_deviation.value] = tol_deviation
        if isinstance(feature, str):
            result[IRAfields.feature_impulse.value] = str(feature)
        else:
            result[IRAfields.feature_impulse.value] = str(feature[1])
            result[IRAfields.feature_impulse_moment.value] = str(feature[0])
        result[IRAfields.feature_response.value] = list(resilience_scenario[ResilienceScenarioSets.kpi.value])[0]
        result[IRAfields.time_to_impact.value] = time_to_impact
        result[IRAfields.time_to_recovery.value] = recovery_moment
        result[IRAfields.recovery_time.value] = recovery_time
        result[IRAfields.max_impact.value] = max_impact
        result[IRAfields.max_impact_moment.value] = max_impact_moment
        result[IRAfields.cum_loss.value] = cum_loss
        result_df = pd.DataFrame(result, index=[feature])
        result_df_all = pd.concat([result_df_all, result_df], ignore_index=False)

    return result_df_all


def set_feature_impulse_shocks(opt_model):
    feature_shocks = np.sqrt(np.diag(opt_model.sigma_u)) * 2
    feature_names = opt_model.names
    results = dict(zip(feature_names, feature_shocks))
    return results


def irf_resilience_analysis_standard(resilience_scenario,
                                     all_diagnostics,
                                     all_models,
                                     forecast_horizon: float = 0.5,
                                     tol_level: float = 0.01):
    # TODO: optimal choice for the forecast horizon?
    # TODO: how to specify the tol_deviation?

    opt_model = get_opt_model(all_diagnostics, all_models)
    forecast_horizon_max = int(round(opt_model.nobs * forecast_horizon, 0))
    opt_irf = get_irf_analysis(opt_model, forecast_horizon_max)
    irf_values = get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario)
    feature_impulse_shocks = set_feature_impulse_shocks(opt_model)
    irf_values_scaled = rescale_response_values(irf_values, feature_impulse_shocks)
    tol_deviation = get_tolerated_kpi_deviation(feature_impulse_shocks, resilience_scenario, tol_level)
    resilience_measures = get_resilience_measure(irf_values_scaled, tol_deviation, resilience_scenario)
    report = create_irf_report(resilience_measures, all_diagnostics, tol_level)

    return report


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

def calculate_mae(results):

    # Filter columns that contain the specified prefix
    resilience_measures = [IRAfields.time_to_impact.value,
                           IRAfields.recovery_time.value,
                           IRAfields.max_impact.value,
                           IRAfields.cum_loss.value]
    for measure in resilience_measures:
        relevant_measures = results.filter(like=measure, axis=1)
        detect = relevant_measures.filter(like=SuffixEvaluation.detected.value, axis=1)
        actual = relevant_measures.filter(like=SuffixEvaluation.actual.value, axis=1)
        results[measure+'_MAE'] = detect.values- actual.values


    results_avg_MAE = {}
    relevant_measures = results.filter(like='_MAE', axis=1)
    for measure_mai in relevant_measures.columns:
        results_avg_MAE[measure_mai + '_MAE_avg'] = round(np.abs(relevant_measures[measure_mai]).mean(),4)

    return results_avg_MAE


def accuracy_comparison(irf_calculated, irf_actual, all_diagnostics, all_models, resilience_scenario):
    disruption_df = get_detected_disruptions(all_diagnostics, all_models, resilience_scenario)

    results = disruption_df.copy(deep=True)
    results.reset_index(inplace=True)
    results.loc[:, 'id'] = results[Disruption.disruption_moment.value].astype(str) + '+' + results[Disruption.feature.value]


    # Prepare detected resilience
    eval_columns = [Diagnostics.log_name.value,
                    # 'window',
                    # 'model_id'
                    # 'tol_level',
                    Disruption.disruption_moment.value,
                    Disruption.feature.value,
                    IRAfields.tol_deviation.value,
                    IRAfields.tol_deviation.value,
                    IRAfields.time_to_impact.value,
                    IRAfields.recovery_time.value,
                    IRAfields.max_impact.value,
                    IRAfields.cum_loss.value]
    detected = irf_calculated[eval_columns].copy(deep=True)
    detected.loc[:, 'id'] = detected[Disruption.disruption_moment.value].astype(str) + '+' + detected[Disruption.feature.value]

    # merge results with calculated
    results = pd.merge(results, detected, how='left', on='id')


    # Prepare actual resilience
    actual = irf_actual.copy(deep=True)
    actual.loc[:, 'id'] = actual[Disruption.disruption_moment.value].astype(str) + '+' + actual[Disruption.feature.value]
    eval_columns = ['id',
                     IRAfields.time_to_impact.value,
                     IRAfields.recovery_time.value,
                     IRAfields.max_impact.value,
                     IRAfields.cum_loss.value]
    actual = actual[eval_columns]

    # Merge results with actual
    suffix = (SuffixEvaluation.detected.value, SuffixEvaluation.actual.value)
    results = pd.merge(results, actual, how='left', on='id', suffixes=suffix)

    return results


def calculate_time_series(log_path, window, resilience_scenario):
    log_object = util.try_to_load_log_object(log_path, window, resilience_scenario)
    if log_object is None:
        log_object = fc.EventLogClass(log_path, window, resilience_scenario)
        util.save_log_object_to_interim_folder(log_object, log_path, window, resilience_scenario)

    return log_object


def approach(setting):
    # Extract settings
    log_path, window, percentiles, trends, resilience_scenario = setting

    all_diagnostics = pd.DataFrame()
    all_models = []
    model_id = 1

    log_object = calculate_time_series(log_path, window, resilience_scenario)
    data_clean = util.data_clean_up(log_object.metrics_df)
    for percentile in percentiles:
        data = util.remove_workup_and_cool_down_phases(data_clean, q_level=percentile)
        data_clean_train, data_clean_test = util.split_data(log_object, data)
        # TODO: check for minimal number of observation
        disruptions = util.detect_actual_disruption(data)
        scope_features = util.generate_feature_combinations(resilience_scenario, only_base=True)
        for feature_combi in scope_features:
            data_clean_train_temp = data_clean_train[feature_combi]
            for trend in trends:
                try:
                    model = VAR(data_clean_train_temp)
                    model_fitted = model.fit(ic='aic', verbose=False, trend=trend)
                    all_models.append([model_id, model_fitted, disruptions, data_clean_train, data_clean_test])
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
    all_diagnostics, opt_model_found = optimal_model_selection(all_diagnostics)
    # Conduct IRF for resilience analysis
    if opt_model_found:
        irf_results = irf_resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models)

        irf_results_eval_predicted = irf_resilience_analysis_disruption(resilience_scenario, all_diagnostics,
                                                                        all_models)
        irf_results_eval_actual = get_actual_response(resilience_scenario, all_diagnostics, all_models)
        evaluation = accuracy_comparison(irf_results_eval_predicted, irf_results_eval_actual, all_diagnostics, all_models, resilience_scenario)
        evaluation_mae = calculate_mae(evaluation)
        evaluation_mae[Diagnostics.log_name.value] = log_path.name
        evaluation_mae_df = pd.DataFrame(evaluation_mae, index=[log_path.name])
    else:
        irf_results = pd.DataFrame()
        evaluation_mae_df = pd.DataFrame()

    return evaluation_mae_df


def get_resilience_measures_from_actual_data(kpi_df, feature, time_stamp):
    data_row = {}
    values = kpi_df.values
    tolerance = 0.1
    values_over_tol_level = [h for h, v in enumerate(values) if
                             (v >= 0 and v >= tolerance) or (v < 0 and v < tolerance)]
    if values_over_tol_level:
        data_row['actual_impact_delay'] = values_over_tol_level[0]
        data_row['actual_impact_max'] = np.max(values[values_over_tol_level])
        data_row['actual_impact_recovery_moment'] = values_over_tol_level[-1]
        data_row['actual_impact_recovery'] = data_row['actual_impact_recovery_moment'] - data_row[
            'actual_impact_delay'] + 1
        data_row['actual_cum_effect'] = values[values_over_tol_level].cumsum()[-1]
    else:
        data_row['actual_impact_delay'] = 0
        data_row['actual_impact_max'] = 0
        data_row['actual_impact_recovery_moment'] = 0
        data_row['actual_impact_recovery'] = 0
        data_row['actual_cum_effect'] = 0

    data_row[Disruption.feature.value] = feature
    data_row[Disruption.disruption_moment.value] = time_stamp

    data_row_df = pd.DataFrame.from_dict([data_row])
    data_row_df = data_row_df.set_index('time')
    return data_row_df


def get_train_and_test_data_splits(all_diagnostics, all_models):
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    data_clean_train = [item[3] for item in all_models if item[0] == opt_model_id[0]][0]
    data_clean_test = [item[4] for item in all_models if item[0] == opt_model_id[0]][0]

    return data_clean_train, data_clean_test


def extract_and_normalize_actual_kpi_values(data_clean_train, kpi, feature, disruption_moment, opt_model):
    # TODO: align on this calculations for ACTUAL KPI VALUES
    forecast_horizon_max = opt_model.k_ar * 3
    past_horizon = forecast_horizon_max * 2

    kpi_values = data_clean_train[kpi]
    idx = data_clean_train.index.get_indexer([disruption_moment], method='nearest')[0] + 1
    past_interval = max(0, idx - past_horizon)
    kpi_values_mean = kpi_values[past_interval:idx].mean()
    future_interval = min(idx + forecast_horizon_max, len(kpi_values))
    kpi_values_forecast = kpi_values[idx:future_interval]
    kpi_values_norm = kpi_values_forecast - kpi_values_mean
    kpi_values_norm.name = feature
    kpi_values_norm_df = kpi_values_norm.to_frame().reset_index(drop=True).transpose()
    #kpi_values_norm_df[Disruption.feature.value] = feature
    kpi_values_norm_df[Disruption.disruption_moment.value] = disruption_moment
    kpi_values_norm_df.set_index([Disruption.disruption_moment.value, kpi_values_norm_df.index], inplace=True)

    return kpi_values_norm_df


def get_actual_response(resilience_scenario, all_diagnostics, all_models, tol_level: float = 0.01):
    kpi = list(resilience_scenario[ResilienceScenarioSets.kpi.value])[0]
    # Updated version
    opt_model = get_opt_model(all_diagnostics, all_models)
    disruption_df = get_detected_disruptions(all_diagnostics, all_models, resilience_scenario)
    data_clean_train, data_clean_test = get_train_and_test_data_splits(all_diagnostics, all_models)

    # Get KPI tolerated deviation
    feature_impulse_shocks = set_feature_impulse_shocks(opt_model)
    tol_deviation = get_tolerated_kpi_deviation(feature_impulse_shocks, resilience_scenario, tol_level)

    report_all = pd.DataFrame()
    for feature, disruption_data in disruption_df.groupby(Disruption.feature.value):
        for disruption_moment, disruption_record in disruption_data.iterrows():
            actuals_df = extract_and_normalize_actual_kpi_values(data_clean_train,
                                                                 kpi,
                                                                 feature,
                                                                 disruption_moment,
                                                                 opt_model)

            resilience_measures = get_resilience_measure(actuals_df, tol_deviation, resilience_scenario)

            report = create_irf_report(resilience_measures, all_diagnostics, tol_level)
            report_all = pd.concat([report_all, report])

    return report_all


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
