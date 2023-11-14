import numpy as np
import pandas as pd

from packages.axillary_classes import ResilienceScenarioSets, Disruption, IRAfields, SuffixEvaluation, Diagnostics
from packages.impulse_response_analysis import get_opt_model, get_irf_analysis, \
    get_kpi_response_to_impulse_in_disruption_features, set_feature_impulse_shocks, get_tolerated_kpi_deviation, \
    get_resilience_measure, create_irf_report, get_resilience_measure_new


def get_detected_disruptions(all_diagnostics, all_models, resilience_scenario):
    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    disruption_df = [item[2] for item in all_models if item[0] == opt_model_id[0]][0]
    kpi = list(resilience_scenario[ResilienceScenarioSets.kpi.value])[0]
    disruption_df = disruption_df[disruption_df[Disruption.feature.value] != kpi]

    return disruption_df


def resilience_analysis_disruption(resilience_scenario, all_diagnostics, all_models, forecast_horizon: float = 0.5,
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


def get_train_and_test_data_splits(all_diagnostics, all_models):
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    data_clean_train = [item[3] for item in all_models if item[0] == opt_model_id[0]][0]
    data_clean_test = [item[4] for item in all_models if item[0] == opt_model_id[0]][0]

    return data_clean_train, data_clean_test


def extract_and_normalize_actual_kpi_values_new(data_clean_test, kpi, feature, disruption_moment, opt_model, tol_deviation):

    # Extract KPI values
    kpi_values = data_clean_test[kpi]

    # Get the next moment after the disruption moment
    idx = data_clean_test.index.get_indexer([disruption_moment], method='nearest')[0] + 1

    # Get the relevant KPI values after a disruption
    kpi_feature_values_after_disr = kpi_values[idx:]

    # Get expected KPI value before the disruption
    past_horizon = opt_model.k_ar * 3
    past_interval_start_moment = max(0, idx - past_horizon)
    kpi_feature_values_before_disr = kpi_values[past_interval_start_moment:idx]
    #kpi_values_mean = kpi_feature_values_before_disr.mean()
    kpi_values_mean = kpi_feature_values_before_disr.ewm(alpha=0.6).mean()[-1]

    # Normalize KPI values
    kpi_values_relevant_norm = kpi_feature_values_after_disr - kpi_values_mean
    kpi_values_relevant_norm.name = feature

    # Detect first moment that is greater than the threshold
    output_df = kpi_values_relevant_norm
    output_df = output_df.to_frame()

    temp = kpi_values_relevant_norm.loc[kpi_values_relevant_norm > tol_deviation]
    if len(temp) > 0:
        first_impact_value_moment = temp.index[0]

        # Detect end moment of the first deviation
        temp = kpi_values_relevant_norm[first_impact_value_moment:]
        last_impact_value_moment_list = list(temp.loc[abs(temp) <= tol_deviation].index)
        if len(last_impact_value_moment_list)>0:
            last_impact_value_moment = last_impact_value_moment_list[0]
        else:
            last_impact_value_moment = temp.index[-1]
        output = kpi_values_relevant_norm.loc[first_impact_value_moment:last_impact_value_moment]

        # Transform KPI response to a proper dataframe format
        output_df = output.to_frame().reset_index(drop=True).transpose()
        output_df[Disruption.disruption_moment.value] = disruption_moment
        output_df.set_index([Disruption.disruption_moment.value, output_df.index], inplace=True)

    return output_df


def extract_and_normalize_actual_kpi_values(data_clean_test, kpi, feature, disruption_moment, opt_model):
    forecast_horizon_max = opt_model.k_ar * 3
    past_horizon = forecast_horizon_max * 2

    kpi_values = data_clean_test[kpi]
    idx = data_clean_test.index.get_indexer([disruption_moment], method='nearest')[0] + 1
    past_interval = max(0, idx - past_horizon)
    kpi_values_mean = kpi_values[past_interval:idx].mean()
    future_interval = min(idx + forecast_horizon_max, len(kpi_values))
    kpi_values_forecast = kpi_values[idx:future_interval]
    kpi_values_norm = kpi_values_forecast - kpi_values_mean
    kpi_values_norm.name = feature
    kpi_values_norm_df = kpi_values_norm.to_frame().reset_index(drop=True).transpose()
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
            actuals_df = extract_and_normalize_actual_kpi_values_new(data_clean_test,
                                                                 kpi,
                                                                 feature,
                                                                 disruption_moment,
                                                                 opt_model,
                                                                 tol_deviation)
            resilience_measures = get_resilience_measure(actuals_df, tol_deviation, resilience_scenario)

            #actuals_df = extract_and_normalize_actual_kpi_values(data_clean_test, kpi, feature, disruption_moment, opt_model)
            #resilience_measures = get_resilience_measure(actuals_df, tol_deviation, resilience_scenario)

            report = create_irf_report(resilience_measures, all_diagnostics, tol_level)
            report_all = pd.concat([report_all, report])

    return report_all


def calculate_mae(results, log_path):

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
        results_avg_MAE[measure_mai + '_avg'] = round(np.abs(relevant_measures[measure_mai]).mean(),4)

    results_avg_MAE[Diagnostics.log_name.value] = log_path.name
    results_avg_MAE_df = pd.DataFrame(results_avg_MAE, index=[log_path.name])

    return results_avg_MAE_df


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
