# This scrip stores information about model diagnostics

import pandas as pd
from packages import configurations as config
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from packages.axillary_classes import ResilienceScenarioSets, Diagnostics

def model_diagnostics(log_object, model_fitted, trend, percentile, model_id):
    output = {}
    # General info
    # TODO: make sure we use all relevant information from the model_fitted object
    output[Diagnostics.log_name.value] = log_object.log_name
    output[Diagnostics.features_init_n.value] = len(log_object.metric_name_initial)
    output[Diagnostics.features_init_name.value] = str(log_object.metric_name_initial)
    output[Diagnostics.features_calc.value] = len(log_object.metric_name_calc)
    output[Diagnostics.features_calc_name.value] = str(log_object.metric_name_calc)
    output[Diagnostics.scenario.value] = str(log_object.resilience_scenario)
    output[Diagnostics.model_id.value] = model_id
    output[Diagnostics.f_disruption.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.f_disruptions.value]))
    output[Diagnostics.f_additional.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.f_additionals.value]))
    output[Diagnostics.f_performance.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.kpi.value]))
    output[Diagnostics.features_model.value] = len(model_fitted.names)
    output[Diagnostics.features_model_name.value] = ', '.join(str(x) for x in model_fitted.names)
    #output[Diagnostics.kpi.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.kpi.value]))
    output[Diagnostics.kpi.value] = log_object.kpi
    # Model setting info
    output[Diagnostics.observations.value] = model_fitted.nobs
    output[Diagnostics.window.value] = log_object.step_freq
    output[Diagnostics.wucd.value] = percentile
    output[Diagnostics.trend.value] = trend
    output[Diagnostics.model_order.value] = model_fitted.k_ar
    output[Diagnostics.aic.value] = model_fitted.aic
    output[Diagnostics.aic.value] = model_fitted.bic
    output[Diagnostics.hqic.value] = model_fitted.hqic
    output[Diagnostics.fpe.value] = model_fitted.fpe

    if model_fitted.k_ar > 0:
        # Adequacy test
        kpi_fit = model_fitted.fittedvalues
        res = model_fitted.resid
        kpi_v = kpi_fit + res
        n = model_fitted.nobs
        k = model_fitted.df_model
        output[Diagnostics.R2.value] = round(r2_score(kpi_v, kpi_fit)*100, 2)
        #output[Diagnostics.R2_adj.value] = round(1 - ((1 - r2_score(kpi_v, kpi_fit)) * (n - 1) / (n - k - 1)), 4) * 100
        output[Diagnostics.is_stable.value] = model_fitted.is_stable()
        test_whiteness = model_fitted.test_whiteness(model_fitted.k_ar + 1)
        output[Diagnostics.is_white_noise.value] = test_whiteness.conclusion_str.split(': ')[-1]
    else:
        output[Diagnostics.R2.value] = 0
        #output[Diagnostics.R2_adj.value] = 0
        output[Diagnostics.is_stable.value] = 'na'
        output[Diagnostics.is_white_noise.value] = 'na'

    output[Diagnostics.model_accepted.value] = 'na'
    output_df = pd.DataFrame(output, [0])

    return output_df





def model_diagnostics_plots(model_fitted, kpi, trend, show='on'):
    # Autocorrelation plot
    fig = model_fitted.plot_acorr()
    fig.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_{trend}_plot_acorr.pdf', bbox_inches='tight')
    if show == 'on':
        fig.show()
    plt.close(fig)

    # Impulse Response Analysis¶
    fig = model_fitted.irf(20).plot(orth=False, response=kpi)
    fig.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_{trend}_plot_irf.pdf', bbox_inches='tight')
    if show == 'on':
        fig.show()
    plt.close(fig)

    # The cumulative effects
    fig = model_fitted.irf(20).plot_cum_effects(orth=False, response=kpi)
    fig.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_{trend}_plot_irf_cum.pdf', bbox_inches='tight')
    if show == 'on':
        fig.show()
    plt.close(fig)

    # Forecast Error Variance Decomposition (FEVD)¶
    fig = model_fitted.fevd(10).plot()
    fig.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_{trend}_plot_fevd.pdf', bbox_inches='tight')
    if show == 'on':
        fig.show()
    plt.close(fig)

    return None


