# This script contains auxiliary and utility functions

import os
import sys
from pm4py.objects.log.importer.xes import importer as xes_importer
import packages.configurations as config
import packages.process_features as pf
import pytz
import pickle
import pandas as pd
from scipy import stats
from pathlib import Path
from typing import Optional
from sklearn.model_selection import TimeSeriesSplit

import numpy as np
import time
from copy import deepcopy
from packages.axillary_classes import Disruption, ResilienceScenarioSets, ConfigurationNames
from packages import visualization as visual
from pm4py.algo.filtering.log.end_activities import end_activities_filter
from pm4py.algo.filtering.log.start_activities import start_activities_filter
from pm4py.statistics.start_activities.common import get as start_activities_common
from pm4py.statistics.end_activities.common import get as end_activities_common
import itertools
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timezone

def preprocessing_BPIC20(data_df, log_name):
    if log_name.startswith("BPIC20"):
        datetime_index = data_df.index
        time_scope_start = datetime(2018, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        time_scope_end = datetime(2018, 12, 31, 23, 59, 59, tzinfo=timezone.utc)

        closest_index_start = np.argmin(np.abs(datetime_index - time_scope_start))
        closest_index_end = np.argmin(np.abs(datetime_index - time_scope_end))
        data_df_new = data_df[closest_index_start:closest_index_end].copy(deep=True)

    return data_df_new



def parse_arguments():
    # Check if the number of arguments is between 2 and 5
    if not (1 <= len(sys.argv) <= 5):
        print("Usage: python my_script.py path_to_log [kpi] [disruptions] [additional_features]")
        sys.exit(1)

    # Assign default values to variables
    path_to_log, f_kpi, f_disr, f_add = [None] * 4

    # Iterate over the provided arguments and assign them to variables
    for i, arg in enumerate(sys.argv[1:], start=1):
        if i == 1:
            path_to_log = arg
        elif i == 2:
            f_kpi = arg
        elif i == 3:
            f_disr = arg
        elif i == 4:
            f_add = arg

    return path_to_log, f_kpi, f_disr, f_add




################################################################
################################################################
################################################################



def detect_actual_disruption(data, resilience_scenario, significance: int = 3):

    # TODO: what is the significance level to be used for disruption detection?
    # significance defines a threshold, e.g., 2 standard deviations
    descriptions = pd.DataFrame()

    #features = data.columns.values.tolist()
    features = [value for nested_values in resilience_scenario.values() for value in nested_values]
    features = [feature for feature in features if feature in data.columns.to_list()]
    for i, feature in enumerate(features):
        # Calculate Z-scores
        z_scores = stats.zscore(data[feature])
        # Identify significant outliers
        outliers = (z_scores > significance) | (z_scores < -significance)
        # Average value
        avg_values = data[feature].mean()
        # Filter DataFrame to get rows with significant outliers
        outlier_df = data.loc[outliers][feature].to_frame()
        outlier_df = outlier_df.rename(columns={feature: 'value'})
        outlier_df[Disruption.severity.value] = z_scores[outliers]
        outlier_df[Disruption.feature.value] = feature
        outlier_df[Disruption.feature_mean.value] = avg_values
        outlier_df.index.name = Disruption.disruption_moment.value
        descriptions = pd.concat([descriptions, outlier_df])

    return descriptions


def reorder_columns(df):
    # Separate columns by data type
    string_columns = [col for col in df.columns if isinstance(col, str)]
    integer_columns = [col for col in df.columns if isinstance(col, int)]

    # Reorder columns
    new_order = string_columns + integer_columns

    # Update DataFrame with the new order
    df = df[new_order]

    return df


def get_sign(num):
    if num > 0:
        return 'increase'
    elif num < 0:
        return 'decrease'
    else:
        return 0


def split_data(data, split_par: float = config.DATA_SPLIT):
    idx = int(len(data) * split_par)
    data_train = data.iloc[:idx]
    data_test = data.iloc[idx:]

    # trace_start_moments = [trace[0][config.DEFAULT_TIMESTAMP_ATTR] for trace in log_object.log]
    # total_traces = len(trace_start_moments)
    # split_trace_moment = trace_start_moments[int(split_par * total_traces)]
    # idx = data.index.get_indexer([split_trace_moment], method='nearest')[0]
    # data_train = data.iloc[:idx]
    # data_test = data.iloc[idx:]
    return data_train, data_test


def calc_feature_combination_pairs(data_clean_train, resilience_scenario, option: False):
    features = list(data_clean_train.columns)
    features.sort()
    KPI = list(resilience_scenario[ResilienceScenarioSets.kpi.value])[0]
    feature_combinations = []

    if option:
        features.remove(KPI)
        for i in range(len(features)):
            scope_features = itertools.combinations(features, i + 1)
            scope_features = [list(x) + [KPI] for x in scope_features]
            feature_combinations.extend(scope_features)

    else:
        feature_combinations.append(features + [KPI])

    return feature_combinations

def generate_feature_combinations(resilience_scenario, only_base=config.ONLY_BASE_FEATURES):
    kpi_values = list(resilience_scenario[ResilienceScenarioSets.kpi.value])
    f_disr_values = list(resilience_scenario[ResilienceScenarioSets.f_disruptions.value])
    f_add_values = list(resilience_scenario[ResilienceScenarioSets.f_additionals.value])

    combinations = []
    if only_base:
        base_combination = [value for values in resilience_scenario.values() for value in values]
        combinations = [base_combination]
        # TODO: make sure that additional features are not considered???
    else:
        for kpi_value in kpi_values:
            for r in range(1, len(f_disr_values)+1):
                for f_disr_combination in itertools.combinations(f_disr_values, r):
                    for k in range(0, len(f_add_values)+1):
                        for f_add_combination in itertools.combinations(f_add_values, k):
                            combination = [kpi_value]
                            combination.extend(list(f_disr_combination))
                            combination.extend(list(f_add_combination))

                            combinations.append(combination)

    return combinations




class ExecutionTiming:

    def __init__(self):

        self.main_tic = time.perf_counter()
        self.main_tic_timestamp = time.localtime()

    def report(self):
        self.main_toc_timestamp = time.localtime()
        self.main_toc = time.perf_counter()
        self.run_time = self.main_toc - self.main_tic

        print()
        print()
        print('-' * 80)
        print("Successful program execution")
        print(f"Program start: {time.asctime(self.main_tic_timestamp)}")
        print(f"Program end: {time.asctime(self.main_toc_timestamp)}")
        print(f"Program finished in {self.run_time:0.1f} seconds, {self.run_time / 60:0.1f} minutes,"
              f"{self.run_time / 60 / 60:0.1f} hours")
        print('-' * 80)
        return None


def create_path_to_interim_file(log_path, window: str, resilience_scenario: dict):
    all_features = [value for nested_values in resilience_scenario.values() for value in nested_values]
    all_features.sort()
    #file_name = f'log_object_{log_path.name[:-4]}_{window}_var_{len(all_features)}_{"_".join(all_features)}'
    file_name = f'log_object_{log_path.name[:-4]}_{window}'
    file_path = Path(config.INTERIM_CALC_DIR) / f"{file_name}.pkl"
    return file_path


def save_log_object_to_interim_folder(log_object, log_path, window, resilience_scenario):
    if config.INTERIM_SAVE:
        file_path = create_path_to_interim_file(log_path, window, resilience_scenario)
        file_path = Path(file_path)
        with file_path.open('wb') as file:
            pickle.dump(log_object, file)
            print(f"Interim data for the log object is saved: {file_path}")

    return None

def try_to_load_log_object(log_path, window: str, resilience_scenario: dict):
    """
    Load data from a pickled file if it exists.

    Parameters:
    - window (int): The window parameter.
    - resilience_scenario (dict): The resilience scenario.

    Returns:
    - log_object: The loaded log object if the file exists, None otherwise.
    """
    log_object = None
    if config.INTERIM_USE:
        file_path = create_path_to_interim_file(log_path, window, resilience_scenario)
        if file_path.exists():
            with file_path.open('rb') as file:
                log_object = pickle.load(file)
            print(f"Interim data is used: {log_path}, window: {window}")

    return log_object


def load_data(log_path, log_name):
    if config.INTERIM_USE:
        try:
            n = len(config.RESILIENCE_SCENARIO)
            code = '_'
            for key, values in config.RESILIENCE_SCENARIO.items():
                code += key + '_' + str(values[1]) + '_'
            code = code[:-1]
            with open(f"{config.INTERIM_CALC_DIR}/log_object_{config.FILE_NAME}_{config.WINDOW}_var_{n}_{code}.pkl",
                      'rb') as handle:
                log_object = pickle.load(handle)
            print("Interim data for the log object is used")
        except:
            event_log = load_log(log_path, log_name)
            log_object = compute_log_object_metrics(event_log)
    else:
        event_log = load_log(log_path, log_name)
        log_object = compute_log_object_metrics(event_log)

    # Print calculated variables
    n_initial = len(log_object.metrics.metric_name_initial)
    n_calc = len(log_object.metrics.metric_name_calc)
    print(f"{n_initial} system-level features initially set: {log_object.metrics.metric_name_initial}")
    print(f"{n_calc} system-level features calculated: {log_object.metrics.metric_name_calc}")

    # save log object as a global variable
    #config.LOG_OBJECT = log_object
    # transform the data to a dataframe
    data_initial = log_object.metrics.metrics_to_dataframe()

    return data_initial


def select_case_start_activity(log, decreasing_factor=0):
    start_activities = start_activities_filter.get_start_activities(log)
    sa_list = start_activities_common.get_sorted_start_activities_list(start_activities)
    if decreasing_factor > 0:
        print(f"All start activities: {len(start_activities)}, {start_activities}")
        sa_threshold = start_activities_common.get_start_activities_threshold(sa_list, decreasing_factor)
        sa_list_focus = []
        for sa, sa_frequency in sa_list:
            if sa_frequency >= sa_threshold:
                sa_list_focus.append(sa)
        print(f"Selected start activities: {len(sa_list_focus)}, {sa_list_focus}")
    else:
        print(f"All start activities are in scope")
        sa_list_focus = [case[0] for case in sa_list]
    return sa_list_focus


def select_case_end_activity(log, decreasing_factor=0):
    end_activities = end_activities_filter.get_end_activities(log)
    ea_list = end_activities_common.get_sorted_end_activities_list(end_activities)
    if decreasing_factor > 0:
        print(f"All end activities: {len(end_activities)}, {end_activities}")
        ea_threshold = start_activities_common.get_start_activities_threshold(ea_list, decreasing_factor)
        ea_list_focus = []
        for sa, sa_frequency in ea_list:
            if sa_frequency >= ea_threshold:
                ea_list_focus.append(sa)
        print(f"Selected end activities: {len(ea_list_focus)}, {ea_list_focus}")
    else:
        print(f"All end activities are in scope")
        ea_list_focus = [case[0] for case in ea_list]

    return ea_list_focus


def remove_workup_and_cool_down_phases(log_object, data, q_level):
    # select active cases without zeros
    data_without_zeros = log_object.act_c[log_object.act_c > 2].dropna()

    # TODO: sometimes there are period without or with only one trace that makes sense to ignore
    #data_without_zeros = wucd_act_c[wucd_act_c > 0]

    # warm-up detection based on active cases
    cut_value = np.quantile(data_without_zeros, q_level)
    in_scope_windows = [idx for idx, val in enumerate(log_object.act_c.values) if val > cut_value]
    warm_up_cut_window = in_scope_windows[0]
    # cool-down detection based on active cases
    cool_down_cut_window = in_scope_windows[-1]
    result = data[warm_up_cut_window:cool_down_cut_window]

    return result

def data_smoothing(data_clean, alpha: float = config.EXP_SMOOTHING):
    data_clean_smoothed = data_clean.ewm(alpha=alpha, adjust=False).mean()
    #visual.plot_process_subfeatures(data_clean, file_name=f'Before smoothing')
    #visual.plot_process_subfeatures(data_clean_smoothed, file_name=f'After smoothing (alpha={alpha})')

    return data_clean_smoothed


def data_clean_up(data_initial):
    # drop columns with np.nan values for all rows
    data = data_initial.dropna(axis=1, how='all')

    # Drop first rows with np.nan until the first with non-nan
    data = data[data.notnull().all(axis=1).argmax():]

    # remove columns with constant values
    data = data.loc[:, (data != data.iloc[0]).any()]

    return data


def get_all_case_and_event_attributes(list_of_event_logs):
    output = {}
    for log_name, log_path in list_of_event_logs.items():
        event_log = load_log(log_path, log_name)
        case_attr, event_attr = get_attributes_values(event_log)
        output.update({log_name: {'case_attr': case_attr, 'event_attr': event_attr}})

    df = pd.DataFrame(output)
    df.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/all_attributes_names.csv', index=True)

    return output


def extract_relevant_case_level_attr(log):
    # Find case_level attributes that are relevant for all traces
    case_attr_scope_all = []
    for trace in log:
        case_attr_scope_all.append(set(trace.attributes.keys()))
    case_attr_scope = case_attr_scope_all[0].intersection(*case_attr_scope_all)

    # get relevant case-level attribute names and their values as a dictionary
    case_attr = {}
    for trace in log:
        for key, value in trace.attributes.items():
            if key in case_attr_scope and \
                    key != 'concept:name' and \
                    key != 'variant' and \
                    key != 'variant-index' and \
                    key != 'creator':
                if key in case_attr.keys():
                    case_attr[key].add(value)
                else:
                    case_attr[key] = {value}

    # Adjustment of the case-level attribute keys (removing)
    case_attr_dict = deepcopy(case_attr)
    for key in case_attr.keys():
        # remove case attributes that have in total only one instance or the size of the instances equals the log length
        if len(case_attr_dict[key]) == len(log) or len(case_attr_dict[key]) == 1:
            del case_attr_dict[key]
            break
        if not all([isinstance(item, str) for item in list(case_attr_dict[key])]):
            del case_attr_dict[key]
            break
        for item in list(case_attr_dict[key]):
            if not isinstance(item, str) or item.isnumeric():
                del case_attr_dict[key]
                break

    if not case_attr_dict:
        print("Done: no relevant case-level attributes detected")

    return case_attr_dict

def get_attributes_values(log, option: str = 'len'):
    all_case_attr, all_event_attr = case_and_event_attributes_names(log)
    all_case_attr_dict = {}
    all_event_attr_dict = {}

    for trace in log:
        for c_attr in all_case_attr:
            if trace.attributes.get(c_attr) is not None:
                if c_attr in all_case_attr_dict:
                    all_case_attr_dict[c_attr].append(trace.attributes[c_attr])
                else:
                    all_case_attr_dict[c_attr] = [trace.attributes[c_attr]]

        for event in trace:
            for attr in all_event_attr:
                if event.get(attr) is not None:
                    if attr in all_event_attr_dict:
                        all_event_attr_dict[attr].append(event[attr])
                    else:
                        all_event_attr_dict[attr] = [event[attr]]

    if option == 'set':
        for key, value in all_case_attr_dict.items():
            all_case_attr_dict[key] = set(value)
        for key, value in all_event_attr_dict.items():
            all_event_attr_dict[key] = set(value)
    else:
        for key, value in all_case_attr_dict.items():
            all_case_attr_dict[key] = len(set(value))
        for key, value in all_event_attr_dict.items():
            #print(key, type(value[0]))
            try:
                all_event_attr_dict[key] = len(set(value))
            except:
                all_event_attr_dict[key] = len(value)


    # remove case and event attributes with just one inique value
    all_case_attr_dict = {key: value for key, value in all_case_attr_dict.items() if value > 1}
    all_event_attr_dict = {key: value for key, value in all_event_attr_dict.items() if value > 1}

    return all_case_attr_dict, all_event_attr_dict

def case_and_event_attributes_names(log):
    all_case_attr = []
    all_event_attr = []

    for trace in log:
        all_case_attr.append(set(trace.attributes.keys()))
        for event in trace:
            all_event_attr.append(set(event.keys()))

    #all_event_attr = all_event_attr[0].intersection(*all_event_attr)
    #all_case_attr = all_case_attr[0].intersection(*all_case_attr)
    all_event_attr = all_event_attr[0].union(*all_event_attr)
    all_case_attr = all_case_attr[0].union(*all_case_attr)
    return all_case_attr, all_event_attr






def process_argument(arg, default=None):
    # Convert string representation of a single value or a list to an disctionary list
    if arg is None:
        return default
    elif ',' in arg:
        return {arg.split(',')}
    elif not arg:
        return {}
    else:
        return {arg}


def load_event_log_names_new(input_folder=None, accepted_extension: str = '.xes'):

    if input_folder is None:
        input_dir = Path(config.DEFAULT_INPUT_DIR)
    else:
        input_dir = Path(input_folder)
    # Use rglob to recursively find all files with a specified extension
    files = [file for file in input_dir.iterdir() if file.is_file() and file.suffix == accepted_extension]

    if not files:
        raise FileNotFoundError("No files found with the specified extension in the input directory.")

    return files



def load_event_log_names(input_folder: config.DEFAULT_INPUT_DIR):
    list_of_files = {}
    for dir_path, dir_names, filenames in os.walk(input_folder):
        for filename in filenames:
            # if filename.endswith('.xes') or filename.endswith('.csv'):
            if filename.endswith('.xes'):
                list_of_files[filename] = os.sep.join([dir_path])

    if not list_of_files:
        print("The input directory is empty")
        sys.exit()
    return list_of_files

def load_log_new(file_path):
    variant = xes_importer.Variants.ITERPARSE
    parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
    log_temp = xes_importer.apply(file_path.as_posix(), variant=variant, parameters=parameters)
    log = timestamps_to_utc(log_temp)

    return log


def load_log(file_path, file_name):
    if file_name.endswith('.xes'):
        variant = xes_importer.Variants.ITERPARSE
        parameters = {variant.value.Parameters.TIMESTAMP_SORT: True}
        log_temp = xes_importer.apply(os.path.join(file_path, file_name), variant=variant, parameters=parameters)
        log = timestamps_to_utc(log_temp)

    else:
        print("The import file is not in the xes-format")
        sys.exit()
    return log

def compute_log_object_metrics(event_log):
    log_object = pf.EventLogClass(event_log)
    n = len(config.RESILIENCE_SCENARIO)
    code = '_'
    for key, values in config.RESILIENCE_SCENARIO.items():
        code += key + '_' + str(values[1]) + '_'
    code = code[:-1]
    try:
        with open(f"{config.INTERIM_CALC_DIR}/log_object_{config.FILE_NAME}_{config.WINDOW}_var_{n}_{code}.pkl",
                  "wb") as handle:
            pickle.dump(log_object, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("Interim data for the log object is saved")
    except:
        print("Interim data for the log object could not be saved")

    return log_object


def timestamps_to_utc(log):
    for trace in log:
        for event in trace:
            try:
                event['time:timestamp'] = event['time:timestamp'].astimezone(pytz.utc)
            except:
                pass
    return log


def get_opt_model(all_diagnostics, all_models):
    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    opt_model = [item[1] for item in all_models if item[0] == opt_model_id[0]][0]
    return opt_model

def get_opt_model_data_before(all_diagnostics, all_models):
    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    opt_model_data = [item[2] for item in all_models if item[0] == opt_model_id[0]][0]
    return opt_model_data

def get_opt_model_data_after(all_diagnostics, all_models):
    # Select optimal model, its diagnostics and id, and corresponding disruptions
    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()
    opt_model_data = [item[3] for item in all_models if item[0] == opt_model_id[0]][0]
    return opt_model_data

def get_optimal_model_id(all_diagnostics):

    opt_model_diagnostics = all_diagnostics[all_diagnostics.optimal == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()

    return opt_model_id[0]

def get_accepted_model_ids(all_diagnostics):

    opt_model_diagnostics = all_diagnostics[all_diagnostics.model_accepted == 'yes'].copy(deep=True)
    opt_model_id = opt_model_diagnostics.model_id.to_list()

    return opt_model_id

def get_train_and_test_data_splits(all_diagnostics, all_models):
    opt_model_id = get_optimal_model_id(all_diagnostics)
    data_clean_train = [item[3] for item in all_models if item[0] == opt_model_id][0]
    data_clean_test = [item[4] for item in all_models if item[0] == opt_model_id][0]

    return data_clean_train, data_clean_test


def get_var_model_and_datasets(model_id, all_models):
    var_model = [item[1] for item in all_models if item[0] == model_id][0]
    train_data = [item[3] for item in all_models if item[0] == model_id][0]
    test_data = [item[4] for item in all_models if item[0] == model_id][0]
    return  var_model, train_data, test_data


def creat_settings(log_paths, configurations, eval_config=None):
    # define specific parameter
    if eval_config is None:
        data_split = config.DATA_SPLIT
        exp_smoothing = config.EXP_SMOOTHING
        only_base_feature = config.ONLY_BASE_FEATURES
    else:
        data_split, exp_smoothing, only_base_feature = eval_config


    all_settings = []
    for path in log_paths:
        settings = []
        for window in configurations[ConfigurationNames.window.value]:
            setting = [path, window,
                       configurations[ConfigurationNames.percentile.value],
                       configurations[ConfigurationNames.trend.value],
                       data_split,
                       exp_smoothing,
                       only_base_feature]
            settings.append(setting)
        all_settings.append(settings)

    return all_settings
