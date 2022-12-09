import pandas as pd
import numpy as np
from packages import configuration as config, visualization as visual
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score



def model_R2(model_fitted, kpi):
    kpi_fit = model_fitted.fittedvalues[kpi]
    res = model_fitted.resid[kpi]
    kpi_v = kpi_fit + res
    return 1 - np.sum(res.values ** 2) / np.sum((kpi_v.values - kpi_v.values.mean()) ** 2)


def model_R2_adj(model_fitted, kpi):
    R2 = model_R2(model_fitted, kpi)
    n = model_fitted.nobs
    k = model_fitted.df_model
    return 1 - ((1 - R2) * (n - 1) / (n - k - 1))


def model_diagnostics(model_fitted, trend, percentile, data_temp):
    output = {}
    # General info
    output['log_name'] = config.FILE_NAME
    output['features_init_n'] = len(config.LOG_OBJECT.metrics.metric_name_initial)
    output['features_init_name'] = str(config.LOG_OBJECT.metrics.metric_name_initial)
    output['features_calc'] = len(config.LOG_OBJECT.metrics.metric_name)
    output['features_calc_name'] = str(config.LOG_OBJECT.metrics.metric_name)
    output['resilience_scenario'] = str(config.RESILIENCE_SCENARIO)
    output['features_D'] = str(list(config.FEATURES_D.keys()))
    output['features_A'] = str(list(config.FEATURES_A.keys()))
    output['features_P'] = str(list(config.FEATURES_P.keys()))
    output['features_model'] = len(model_fitted.names)
    output['features_model_name'] = ', '.join(str(x) for x in model_fitted.names)
    output['kpi'] = config.KPI

    # Model setting info
    output['observations'] = model_fitted.nobs
    output['window'] = config.WINDOW
    output['wucd'] = percentile
    output['trend'] = trend
    output['var_p'] = model_fitted.k_ar
    #output['stationary_adf_c'] = str((data_temp.apply(lambda x: adfuller(x, autolag='AIC', regression='c')[1], axis=0) <= 0.05).values)
    #output['stationary_adf_ct'] = str((data_temp.apply(lambda x: adfuller(x, autolag='AIC', regression='ct')[1], axis=0) <= 0.05).values)
    #output['stationary_kpss_c'] = str((data_temp.apply(lambda x: kpss(x, regression='c')[1], axis=0) >= 0.05).values)
    #output['stationary_kpss_ct'] = str((data_temp.apply(lambda x: kpss(x, regression='ct')[1], axis=0) >= 0.05).values)

    output['aic'] = model_fitted.aic
    output['bic'] = model_fitted.bic
    output['hqic'] = model_fitted.hqic
    output['fpe'] = model_fitted.fpe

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
    #output['scale_factor'] = 'na'
    #output['impact_delay'] = 'na'
    #output['impact_max'] = 'na'
    #output['impact_recovery'] = 'na'
    #output['cum_effect'] = 'na'


    output_df = pd.DataFrame(output, [0])

    return output_df


def model_adequacy_check(model_diagnostics):
    selected = False
    # check model adequacy and accept or reject it
    for i, row in model_diagnostics.iterrows():
        if row['log_name'] == config.FILE_NAME and row['is_stable'] == True and row['test_whiteness'] == 'fail to reject H_0':
            # output['test_normality'] == 'reject H_0':
            model_diagnostics.loc[i, 'model_accepted'] = 'yes'
            selected = True
        else:
            model_diagnostics.loc[i, 'model_accepted'] = 'no'

    return selected


def select_best_model_data(model_diagnostics, model_fitted_all):
    # Selection based model based on R2_adj
    best_setting_index = model_diagnostics.loc[model_diagnostics['model_accepted'] == 'yes'].R2_adj.idxmax()
    best_settings = model_diagnostics.loc[best_setting_index]
    data_opt, model_fitted_opt = model_fitted_all[best_setting_index]
    model_diagnostics['optimal'] = 'no'
    model_diagnostics.loc[best_setting_index, 'optimal'] = 'yes'

    return model_fitted_opt, data_opt, best_settings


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


