import numpy as np
import pandas as pd
from pandas import Timestamp

from packages.axillary_classes import IRAfields, ResilienceScenarioSets
from packages.utilities import get_opt_model
from scipy import stats, integrate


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


def get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario):

    result_expected = pd.DataFrame()

    kpi = [feature for feature in opt_irf.model.names if feature in resilience_scenario[ResilienceScenarioSets.kpi.value]][0]
    kpi_index = opt_irf.model.names.index(kpi)

    for feature_index, feature in enumerate(opt_irf.model.names):
        if feature != kpi:
            temp = pd.DataFrame()
            for horizon_h, response_values in enumerate(opt_irf.irfs):
                response_values_selected = response_values[kpi_index][feature_index]
                selected_value_df = pd.DataFrame(response_values_selected, index=[feature], columns=[horizon_h])
                temp = pd.concat([temp, selected_value_df], axis=1)
            result_expected = pd.concat([result_expected, temp], axis=0)

    # get standard errors
    result_stderr = pd.DataFrame()
    for feature_index, feature in enumerate(opt_irf.model.names):
        if feature != kpi:
            temp = pd.DataFrame()
            for horizon_h, response_values in enumerate(opt_irf.stderr()):
                response_values_selected = response_values[kpi_index][feature_index]
                selected_value_df = pd.DataFrame(response_values_selected, index=[feature], columns=[horizon_h])
                temp = pd.concat([temp, selected_value_df], axis=1)
            result_stderr = pd.concat([result_stderr, temp], axis=0)


    return result_expected, result_stderr


def get_irf_analysis(opt_model, forecast_horizon):
    ir_analysis_successful = True
    try:
        irf_results_local = opt_model.irf(forecast_horizon)
        return irf_results_local, ir_analysis_successful
    except:
        print("IRAnalysis failed!")
        ir_analysis_successful = False
        return None, ir_analysis_successful


def rescale_response_values(irf_values, shocks):
    irf_values_scaled = pd.DataFrame()

    for feature, values in irf_values.iterrows():
        rescale_factor = shocks[feature]
        values_rescaled = values * rescale_factor
        irf_values_scaled = pd.concat([irf_values_scaled, values_rescaled], axis=1)

    irf_values_scaled = irf_values_scaled.transpose()

    return irf_values_scaled



def get_resilience_measure_new(irf_values_scaled, tol_deviation, resilience_scenario):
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
        if isinstance(feature, str) or isinstance(feature, Timestamp):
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

def get_resilience_measure(irf_values_scaled, tol_deviation, resilience_scenario):
    result_df_all = pd.DataFrame()

    if irf_values_scaled is None:
        time_to_impact = 'failed'
        recovery_moment = 'failed'
        recovery_time = 'failed'
        max_impact = 'failed'
        max_impact_moment = 'failed'
        cum_loss = 'failed'
        result_df_all = set_ir_analysis_results(tol_deviation, 'failed', resilience_scenario, time_to_impact,
                                            recovery_moment, recovery_time, max_impact, max_impact_moment, cum_loss)
    else:
        for feature, response_values in irf_values_scaled.iterrows():
            deviation_periods = [i for i, v in enumerate(response_values.values) if abs(v) > tol_deviation]
            if deviation_periods:
                time_to_impact = deviation_periods[0]
                recovery_moment = deviation_periods[-1]
                recovery_time = recovery_moment - time_to_impact + 1
                max_deviation_index, max_deviation_value = max(enumerate(response_values.values), key=lambda x: abs(x[1]))
                max_impact = max_deviation_value
                max_impact_moment = max_deviation_index
                #cum_loss = response_values[deviation_periods].cumsum().iloc[-1] - tol_deviation * len(deviation_periods)
                cum_loss = integrate.trapezoid((response_values[deviation_periods] - tol_deviation))
            else:
                time_to_impact = 0
                recovery_moment = 0
                recovery_time = 0
                max_impact = 0
                max_impact_moment = 0
                cum_loss = 0

            result_df = set_ir_analysis_results(tol_deviation, feature, resilience_scenario, time_to_impact, recovery_moment,
                                    recovery_time, max_impact, max_impact_moment, cum_loss)
            result_df_all = pd.concat([result_df_all, result_df], ignore_index=False)

    return result_df_all

def set_ir_analysis_results(tol_deviation, feature, resilience_scenario, time_to_impact, recovery_moment, recovery_time, max_impact, max_impact_moment, cum_loss):
    result = {}
    result[IRAfields.tol_deviation.value] = tol_deviation
    if isinstance(feature, str) or isinstance(feature, Timestamp):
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

    return result_df


def set_feature_impulse_shocks(opt_model, std_factor: int = 2):
    feature_shocks = np.sqrt(np.diag(opt_model.sigma_u)) * std_factor
    feature_names = opt_model.names
    results = dict(zip(feature_names, feature_shocks))
    return results


def resilience_analysis_standard(resilience_scenario,
                                 all_diagnostics,
                                 all_models,
                                 forecast_horizon: float = 0.5,
                                 tol_level: float = 0.1):
    # TODO: optimal choice for the forecast horizon?
    # TODO: how to specify the tol_deviation?

    opt_model = get_opt_model(all_diagnostics, all_models)
    forecast_horizon_max = int(round(opt_model.nobs * forecast_horizon, 0))
    opt_irf, ir_analysis_successful = get_irf_analysis(opt_model, forecast_horizon_max)

    #import matplotlib.pyplot as plt
    #opt_irf.plot(plot_stderr=True)
    #plt.show()

    #model_features = opt_irf.model.names
    #kpi_feature = [string for string in opt_irf.model.names if 'lead_time' in string]

    #for feature in model_features:
    #    if 'lead_time' not in feature:
    #        opt_irf.plot(impulse=feature, response=kpi_feature[0], plot_stderr=True)
    #        plt.show()



    if ir_analysis_successful:
        irf_values, irf_stderr = get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario)
        feature_impulse_shocks = set_feature_impulse_shocks(opt_model)
        irf_values_scaled = rescale_response_values(irf_values, feature_impulse_shocks)
        irf_stderr_scaled = rescale_response_values(irf_stderr, feature_impulse_shocks)
        tol_deviation = get_tolerated_kpi_deviation(feature_impulse_shocks, resilience_scenario, tol_level)
        resilience_measures = get_resilience_measure(irf_values_scaled, tol_deviation, resilience_scenario)

        # Extend report with upper values
        q = stats.norm.ppf(1 - 0.05 / 2)
        irf_values_scaled_upper = irf_values_scaled + q * irf_stderr_scaled
        resilience_measures_upper = get_resilience_measure(irf_values_scaled_upper, tol_deviation, resilience_scenario)
        scope_columns = ['time_to_impact',
                         'time_to_recover',
                         'recovery_time',
                         'maximum_impact',
                         'max_impact_moment',
                         'cum_loss']
        resilience_measures_upper = resilience_measures_upper[scope_columns]
        resilience_measures_upper.columns = ['upper_' + col for col in resilience_measures_upper.columns]
        resilience_measures = pd.merge(resilience_measures, resilience_measures_upper, left_index=True, right_index=True, how='left')

        # Extend report with lower values
        irf_values_scaled_lower = irf_values_scaled - q * irf_stderr_scaled
        resilience_measures_lower = get_resilience_measure(irf_values_scaled_lower, tol_deviation, resilience_scenario)
        resilience_measures_lower = resilience_measures_lower[scope_columns]
        resilience_measures_lower.columns = ['lower_' + col for col in resilience_measures_lower.columns]
        resilience_measures = pd.merge(resilience_measures, resilience_measures_lower, left_index=True, right_index=True, how='left')

        report = create_irf_report(resilience_measures, all_diagnostics, tol_level)

    else:
        resilience_measures = get_resilience_measure(None, 'failed', resilience_scenario)
        report = create_irf_report(resilience_measures, all_diagnostics, tol_level)

    return report
