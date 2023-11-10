# This script calculates implemented process features stored in an EventLogClass object

import pandas as pd
from packages import utilities as util
from pm4py.algo.filtering.log.attributes import attributes_filter
from pm4py.statistics.traces.generic.log import case_statistics
import numpy as np
from packages import configurations as config
from tqdm import tqdm
from datetime import date


class EventLogClass:
    """
    Class for calculating process attributes
    """

    def __init__(self, log_path, window, resilience_scenario):
        """
        :param log: event log in xes format
        """
        self.log = util.load_log_new(log_path)
        self.log_name = log_path.name
        self.step_freq = window
        self.kpi = list(resilience_scenario['kpi'])[0]
        self.starttime = min(attributes_filter.get_attribute_values(self.log, config.DEFAULT_TIMESTAMP_ATTR).keys())
        self.endtime = max(attributes_filter.get_attribute_values(self.log, config.DEFAULT_TIMESTAMP_ATTR).keys())
        timeframe = pd.date_range(start=self.starttime, end=self.endtime, freq=self.step_freq, normalize=True)
        timeframe = timeframe.union(pd.date_range(start=timeframe[-1], periods=2, freq=self.step_freq))
        self.timeframe = timeframe.union(pd.date_range(end=timeframe[0], periods=2, freq=self.step_freq))
        self.timeframe_step = (self.timeframe[1] - self.timeframe[0]).total_seconds()
        self.resilience_scenario = resilience_scenario
        self.metrics = self.compute(resilience_scenario)
        self.metrics_df = self.metrics_to_dataframe()
        self.created = str(date.today())
        self.log_object_id = self.created + '_' + self.log_name + '_' + self.step_freq + '_' + str('_'.join(self.metric_name_calc))

    def compute(self, resilience_scenario):

        all_features = [value for nested_values in resilience_scenario.values() for value in nested_values]
        self.metric_name_initial = all_features
        calc_features = self.compute_standard_features(all_features)
        self.metric_name_calc = calc_features
        not_calculated_features = [item for item in all_features if item not in calc_features]
        if not_calculated_features:
            features_message = "Following features were not calculated: {}".format(', '.join(not_calculated_features))
            print(features_message)

        return None


    def compute_standard_features(self, all_features):

        # Initialization of output variables
        n = len(self.timeframe) - 1
        case_arrival_rate = np.zeros(n)
        case_active = np.zeros(n)
        active_resource = [[] for i in range(n)]
        case_lead_time = [[] for i in range(n)]

        # Get general log info
        case_attr, event_attr = util.get_attributes_values(self.log)
        case_info = case_statistics.get_cases_description(self.log)
        timeframe_timestamps = [x.timestamp() for x in self.timeframe]

        # Check if resource related metric can be calculated
        if config.DEFAULT_RESOURCE_ATTR in event_attr and event_attr[config.DEFAULT_RESOURCE_ATTR] >= 2:
            resource_attr = config.DEFAULT_RESOURCE_ATTR
        else:
            resource_attr = None

        # Main loop
        for trace in tqdm(self.log, desc=f"Standard feature calculations"):
            info = case_info[trace.attributes[config.DEFAULT_CASE_ATTR]]
            windows_start = [i for i, x in enumerate(timeframe_timestamps) if x >= info['startTime']][0]
            windows_end = [i for i, x in enumerate(timeframe_timestamps) if x >= info['endTime']][0]
            windows = [i-1 for i in range(windows_start, windows_end+1)]
            case_arrival_rate[windows[0]] += 1
            case_active[windows] += 1
            case_lead_time[windows[-1]].append(info['caseDuration'])
            # event-level attributes
            if resource_attr is not None:
                for event in trace:
                    # get the relevant window index
                    windows = [i for i, x in enumerate(timeframe_timestamps) if x >= event[config.DEFAULT_TIMESTAMP_ATTR].timestamp()]
                    # get active resources
                    active_resource[windows[0]-1].append(event[resource_attr])

        # Assigning values
        calculated_features = []

        # Active cases is always calculated
        metric_key = config.active_cases
        data_df = pd.DataFrame(case_active, index=self.timeframe[1:], columns=[metric_key])
        data_df.index.name = config.time
        metric_key = config.active_cases
        setattr(self, metric_key, data_df)
        calculated_features.append(metric_key)


        if config.lead_time in all_features:
            metric_key = config.lead_time
            case_lead_time_avg = [sum(x) / (len(x) * self.timeframe_step) if len(x) != 0 else 0 for x in
                                  case_lead_time]
            data_df = pd.DataFrame(case_lead_time_avg, index=self.timeframe[1:], columns=[metric_key])
            data_df.index.name = config.time
            setattr(self, metric_key, data_df)
            calculated_features.append(metric_key)

        if config.arrival_rate in all_features:
            metric_key = config.arrival_rate
            data_df = pd.DataFrame(case_arrival_rate, index=self.timeframe[1:], columns=[metric_key])
            data_df.index.name = config.time
            setattr(self, metric_key, data_df)
            calculated_features.append(metric_key)

        if resource_attr is not None and config.active_resources in all_features:
            metric_key = config.active_resources
            active_resource_unique = [len(set(x)) for x in active_resource]
            data_df = pd.DataFrame(active_resource_unique, index=self.timeframe[1:], columns=[metric_key])
            data_df.index.name = config.time
            setattr(self, metric_key, data_df)
            calculated_features.append(metric_key)

        return calculated_features



    def metrics_to_dataframe(self):

        data = pd.DataFrame()
        for key in self.metric_name_calc:
            data = pd.concat([data, getattr(self, key)], axis=1)

        data = data.rename_axis('factors', axis=1)
        setattr(self, 'data_df', data)

        return data





#
# class EventLogMetrics:
#
#     def __init__(self, resilience_scenario):
#         #self.log_object = log_object
#         metrics = config.RESILIENCE_SCENARIO.copy()
#         self.metric_name = list(metrics.keys())
#         self.metric_name_initial = list(metrics.keys())
#         self.compute(metrics)
#
#     def compute(self, metrics):
#
#         self.compute_standard_features(metrics)
#         for feature_name, config in metrics.items():
#             if feature_name[:2] == 'cl':
#                 self.compute_case_level_features(feature_name, config)
#
#
#     def compute_standard_features(self, metrics):
#
#         # Initialization of output variables
#         n = len(self.log_object.timeframe) - 1
#         case_arrival_rate = np.zeros(n)
#         case_active = np.zeros(n)
#         case_lead_time = [[] for i in range(n)]
#         active_resource = [[] for i in range(n)]
#
#         # Get general log info
#         case_attr, event_attr = util.get_attributes_values(self.log_object.log)
#         case_info = case_statistics.get_cases_description(self.log_object.log)
#         timeframe_timestamps = [x.timestamp() for x in self.log_object.timeframe]
#
#         # Check if resource related metric can be calculated
#         if config.DEFAULT_RESOURCE_ATTR in event_attr and event_attr[config.DEFAULT_RESOURCE_ATTR] >= 2:
#             resource_attr = config.DEFAULT_RESOURCE_ATTR
#         else:
#             resource_attr = 'na'
#
#         # Main loop
#         for trace in tqdm(self.log_object.log, desc=f"Standard feature calculations", leave=False):
#             info = case_info[trace.attributes[config.DEFAULT_CASE_ATTR]]
#             # case-level attributes
#             windows_start = [i for i, x in enumerate(timeframe_timestamps) if x >=  info['startTime']][0]
#             windows_end = [i for i, x in enumerate(timeframe_timestamps) if x >= info['endTime']][0]
#             windows = [i-1 for i in range(windows_start, windows_end+1)]
#             case_arrival_rate[windows[0]] += 1
#             case_active[windows] += 1
#             case_lead_time[windows[-1]].append(info['caseDuration'])
#             # event-level attributes
#             if resource_attr != 'na':
#                 for event in trace:
#                     # get the relevant window index
#                     windows = [i for i, x in enumerate(timeframe_timestamps) if x >= event[config.DEFAULT_TIMESTAMP_ATTR].timestamp()]
#                     # get active resources
#                     active_resource[windows[0]-1].append(event[resource_attr])
#
#
#         # Assigning values
#         if 'lead_time' in config.RESILIENCE_SCENARIO.keys():
#             metric_key = 'lead_time'
#             case_lead_time_avg = [sum(x) / (len(x) * self.log_object.timeframe_step) if len(x) != 0 else 0 for x in
#                                   case_lead_time]
#             data_df = pd.DataFrame(case_lead_time_avg, index=self.log_object.timeframe[1:], columns=[metric_key])
#             data_df.index.name = 'time'
#             setattr(self, metric_key, data_df)
#
#         if 'act_c' in config.RESILIENCE_SCENARIO.keys():
#             metric_key = 'act_c'
#             data_df = pd.DataFrame(case_active, index=self.log_object.timeframe[1:], columns=[metric_key])
#             data_df.index.name = 'time'
#             setattr(self, metric_key, data_df)
#         else:
#             metric_key = 'act_c'
#             data_df = pd.DataFrame(case_active, index=self.log_object.timeframe[1:], columns=[metric_key])
#             data_df.index.name = 'time'
#             metric_key = 'wucd_act_c'
#             setattr(self, metric_key, data_df)
#
#         if 'arr_r' in config.RESILIENCE_SCENARIO.keys():
#             metric_key = 'arr_r'
#             data_df = pd.DataFrame(case_arrival_rate, index=self.log_object.timeframe[1:], columns=[metric_key])
#             data_df.index.name = 'time'
#             setattr(self, metric_key, data_df)
#
#         if resource_attr != 'na' and 'act_r' in config.RESILIENCE_SCENARIO.keys():
#             metric_key = 'act_r'
#             active_resource_unique = [len(set(x)) for x in active_resource]
#             data_df = pd.DataFrame(active_resource_unique, index=self.log_object.timeframe[1:], columns=[metric_key])
#             data_df.index.name = 'time'
#             setattr(self, metric_key, data_df)
#
#         if resource_attr != 'na' and 'act_r_type' in self.metric_name:
#             # calculate values
#             threshold = config.RESILIENCE_SCENARIO['act_r_type'][1]
#             active_resource_by_type = [collections.Counter(x) for x in active_resource]
#             active_resource_by_type_dict = {}
#             for window, data in enumerate(active_resource_by_type):
#                 active_resource_by_type_dict[str(window)] = data
#
#             result = self.nest_dect_to_sorted_df(active_resource_by_type_dict, threshold)
#
#             # assigning values
#             self.metric_name.remove('act_r_type')
#             for attr, attr_v in result.iterrows():
#                 attr_name_created = 'act_r_type' + '_' + attr.replace(' ', '_')
#                 data_df = pd.DataFrame(attr_v.values, index=self.log_object.timeframe[1:], columns=[attr_name_created])
#                 data_df.index.name = 'time'
#                 self.metric_name.append(attr_name_created)
#                 setattr(self, attr_name_created, data_df)
#
#         return None
#
#     def compute_case_level_features(self, feature_name, configurations):
#
#         case_attr_name = configurations[0]
#         threshold = configurations[1]
#
#         # Initial outcome variable
#         periods = [str(i) for i in range(len(self.log_object.timeframe[1:]))]
#         outcome = {}
#         for i in periods:
#             outcome[str(i)] = dict()
#
#         # Pre-processing
#         case_info = case_statistics.get_cases_description(self.log_object.log)
#         timeframe_timestamps = [x.timestamp() for x in self.log_object.timeframe]
#         # Main loop
#         count = 0
#         for trace in tqdm(self.log_object.log, desc=f"Case-level feature calculations '{case_attr_name}'",
#                          leave=False):
#             info = case_info[trace.attributes['concept:name']]
#             windows_start = [i for i, x in enumerate(timeframe_timestamps) if x >=  info['startTime']][0]
#             windows_end = [i for i, x in enumerate(timeframe_timestamps) if x >= info['endTime']][0]
#             if feature_name.split('_')[1] == 'arr':
#                 windows = [windows_start]
#             else:
#                 windows = [i for i in range(windows_start, windows_end)]
#             try:
#                 attr_value = trace.attributes[case_attr_name]
#                 for window in windows:
#                     if attr_value in outcome[str(window)]:
#                         outcome[str(window)][attr_value] += 1
#                     else:
#                         outcome[str(window)][attr_value] = 1
#             except:
#                 count += 1
#                 continue
#         ratio = round(count / len(self.log_object.log) * 100, 2)
#         print(f"Log {config.FILE_NAME}: trace attribute '{case_attr_name}' is not present in {ratio} % of traces")
#
#         # Post-processing
#         result = self.nest_dect_to_sorted_df(outcome, threshold)
#
#         # Assigning values
#         self.metric_name.remove(feature_name)
#         for attr, attr_v in result.iterrows():
#             attr_name_created = feature_name+'_'+case_attr_name+'_'+attr.replace(' ', '_')
#             data_df = pd.DataFrame(attr_v.values, index=self.log_object.timeframe[1:], columns=[attr_name_created])
#             data_df.index.name = 'time'
#             self.metric_name.append(attr_name_created)
#             setattr(self, attr_name_created, data_df)
#
#         return None
#
#     def nest_dect_to_sorted_df(self, dictionary: dict, threshold):
#
#         outcome = pd.DataFrame(dictionary)
#         outcome = outcome.fillna(0)
#         outcome_pd_sort = outcome.loc[outcome.transpose().sum().sort_values(ascending=False).index]
#         outcome_pd_sort_cumsum = outcome_pd_sort.transpose().sum().cumsum()
#         outcome_pd_sort_sum = outcome_pd_sort.transpose().sum().sum()
#         not_relevant_index = list(round(outcome_pd_sort_cumsum / outcome_pd_sort_sum * 100, 2) >= threshold)
#         relevant_index = [not elem for elem in not_relevant_index]
#         #index_to_change = next(i for i, value in enumerate(relevant_index) if value is False)
#         #relevant_index[index_to_change] = True
#         result = outcome_pd_sort[relevant_index]
#         return result
#
#     def to_dataframe(self):
#
#         data = pd.DataFrame()
#         for key in self.metric_name:
#             data = pd.concat([data, getattr(self, key)], axis=1)
#
#         data = data.rename_axis('factors', axis=1)
#         setattr(self, 'data_df', data)
#
#         return data


