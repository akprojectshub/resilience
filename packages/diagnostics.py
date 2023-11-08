# This scrip stores information about model diagnostics

import pandas as pd
from packages import configurations as config
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

def model_diagnostics(log_object, model_fitted, trend, percentile, model_id):
    output = {}
    # General info
    output['log_name'] = log_object.log_name
    output['features_init_n'] = len(log_object.metric_name_initial)
    output['features_init_name'] = str(log_object.metric_name_initial)
    output['features_calc'] = len(log_object.metric_name_calc)
    output['features_calc_name'] = str(log_object.metric_name_calc)
    output['resilience_scenario'] = str(log_object.resilience_scenario)
    output['model_id'] = model_id
    output['features_D'] = str(list(log_object.resilience_scenario['f_disr']))
    output['features_A'] = str(list(log_object.resilience_scenario['f_add']))
    output['features_P'] = str(list(log_object.resilience_scenario['kpi']))
    output['features_model'] = len(model_fitted.names)
    output['features_model_name'] = ', '.join(str(x) for x in model_fitted.names)
    output['kpi'] = str(list(log_object.resilience_scenario['kpi']))
    # Model setting info
    output['observations'] = model_fitted.nobs
    output['window'] = log_object.step_freq
    output['wucd'] = percentile
    output['trend'] = trend
    output['var_p'] = model_fitted.k_ar
    output['aic'] = model_fitted.aic
    output['bic'] = model_fitted.bic
    output['hqic'] = model_fitted.hqic
    output['fpe'] = model_fitted.fpe
    #output['disruption'] = disruptions


    if model_fitted.k_ar > 0:
        # Adequacy test
        kpi_fit = model_fitted.fittedvalues
        res = model_fitted.resid
        kpi_v = kpi_fit + res
        n = model_fitted.nobs
        k = model_fitted.df_model
        output['R2'] = round(r2_score(kpi_v, kpi_fit)*100, 2)
        output['R2_adj'] = round(1 - ((1 - r2_score(kpi_v, kpi_fit)) * (n - 1) / (n - k - 1)), 4) * 100
        output['is_stable'] = model_fitted.is_stable()
        test_whiteness = model_fitted.test_whiteness(model_fitted.k_ar + 1)
        output['test_whiteness'] = test_whiteness.conclusion_str.split(': ')[-1]
    else:
        output['R2'] = 0
        output['R2_adj'] = 0
        output['is_stable'] = 'na'
        output['test_whiteness'] = 'na'

    output['model_accepted'] = 'na'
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


