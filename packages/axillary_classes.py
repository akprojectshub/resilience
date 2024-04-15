from enum import Enum


class ConfigurationNames(Enum):
    window = 'windows'
    percentile = 'percentiles'
    trend = 'trends'
    data_split = 'data_split'
    exp_smoothing = 'exp_smoothing'
    only_base_feature = 'only_base_feature'



class ResilienceScenarioSets(Enum):
    kpi = 'kpi'
    f_disruptions = 'f_disr'
    f_additionals = 'f_add'


class Disruption(Enum):
    severity = 'severity'
    feature = 'impulse_feature'
    size = 'size'
    feature_mean = 'feature_mean'
    disruption_moment = 'disruption_moment'


class ForecastAccuracy(Enum):
    mae = 'MAE'
    mpe = 'MPE'
    mse = 'MSE'
    rmse = 'RMSE'
    bias = 'BIAS'
    bias_sum = 'BIAS_sum'
    bias_avg = 'BIAS_avg'
    bias_norm = 'BIAS_norm'
    mape = 'MAPE'
    wape = 'WAPE'
    mase = 'MASE'
    nd = 'ND'
    train_set_size = 'train_set_size'
    train_set_size_rel = 'train_set_size_rel'


class Diagnostics(Enum):
    log_name = 'log_name'
    features_init_n = 'features_init_n'
    features_init_name = 'features_init_name'
    features_calc = 'features_calc'
    features_calc_name = 'features_calc_name'
    scenario = 'resilience_scenario'
    model_id = 'model_id'
    f_disruption = 'f_disruption'
    f_additional = 'f_additional'
    f_performance = 'f_performance'
    features_model = 'features_model'
    features_model_name = 'features_model_name'
    kpi = 'kpi'
    observations = 'observatons'
    window = 'window'
    wucd = 'wucd'
    trend = 'trend'
    model_order = 'model_order'
    aic = 'aic'
    bic = 'bic'
    hqic = 'hqic'
    fpe = 'fpe'
    R2 = 'R2'
    R2_adj = 'R2_adj'
    is_stable = 'is_stable'
    is_white_noise = 'is_white_noise'
    model_accepted = 'model_accepted'
    model_optimal = 'optimal'

class IRAfields(Enum):
    feature_impulse = 'impulse_feature'
    feature_response = 'response_feature'
    feature_impulse_moment = 'disruption_moment'

    tol_deviation = 'tol_deviation'
    tol_level = 'tol_level'
    feature_avg_value = 'avg_value'
    time_to_impact = 'time_to_impact'
    time_to_recovery = 'time_to_recover'
    recovery_time = 'recovery_time'
    max_impact = 'maximum_impact'
    max_impact_moment = 'max_impact_moment'
    cum_loss = 'cum_loss'

class SuffixEvaluation(Enum):
    actual = '_actual'
    detected = '_detected'

