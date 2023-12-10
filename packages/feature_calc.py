# This script calculates implemented process features stored in an EventLogClass object

import pandas as pd
from packages import utilities as util
from pm4py.algo.filtering.log.attributes import attributes_filter
from pm4py.statistics.traces.generic.log import case_statistics
import numpy as np
from packages import configurations as config
from tqdm import tqdm
from datetime import date
from itertools import chain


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
        self.resilience_scenario = resilience_scenario
        self.kpi = list(resilience_scenario['kpi'])[0]
        self.metric_name_initial = self.get_features_from_resilience_scenario()
        self.starttime = self.get_start_time()
        self.endtime = self.get_end_time()
        self.timeframe = self.get_timeframe()
        self.timeframe_step = (self.timeframe[1] - self.timeframe[0]).total_seconds()
        self.metric_name_calc = []
        self.metrics = self.compute_features()
        self.metrics_df = self.metrics_to_dataframe()
        self.created = str(date.today())
        self.log_object_id = self.created + '_' + self.log_name + '_' + self.step_freq + '_' + str(
            '_'.join(self.metric_name_calc))

    def get_start_time(self):
        starttime = min(attributes_filter.get_attribute_values(self.log, config.DEFAULT_TIMESTAMP_ATTR).keys())
        return starttime

    def get_end_time(self):
        endtime = max(attributes_filter.get_attribute_values(self.log, config.DEFAULT_TIMESTAMP_ATTR).keys())
        return endtime

    def get_timeframe(self):
        timeframe = pd.date_range(start=self.starttime, end=self.endtime, freq=self.step_freq, normalize=True)
        timeframe = timeframe.union(pd.date_range(start=timeframe[-1], periods=2, freq=self.step_freq))
        timeframe = timeframe.union(pd.date_range(end=timeframe[0], periods=2, freq=self.step_freq))
        return timeframe

    def get_features_from_resilience_scenario(self):
        all_features = [value for nested_values in self.resilience_scenario.values() for value in nested_values]
        return all_features

    def compute_features(self):

        self.compute_standard_features()
        if "act_c_types" in self.get_features_from_resilience_scenario():
            self.compute_case_level_features("act_c_types", 'parts')
        return None

    def compute_standard_features(self):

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
        org_attrs = config.DEFAULT_RESOURCE_ATTRS
        valid_keys_to_check = [key for key in org_attrs if key in event_attr]
        if valid_keys_to_check:
            max_key = max(valid_keys_to_check, key=lambda key: event_attr[key])
            resource_attr = max_key
            print(f"Resource attribute in use: {resource_attr} in {self.log_name}")
        else:
            resource_attr = None

        # Main loop
        for trace in tqdm(self.log, desc=f"Standard feature calculations"):
            # get sequence of window ids s.t. a case was active (i.e., w_1.start <= trace_start, trace.end <= window_n.end)
            info = case_info[trace.attributes[config.DEFAULT_CASE_ATTR]]
            windows_start = [i for i, x in enumerate(timeframe_timestamps) if x >= info['startTime']][0]
            windows_end = [i for i, x in enumerate(timeframe_timestamps) if x >= info['endTime']][0]
            windows = [i for i in range(windows_start - 1, windows_end)]

            # define base process features
            case_arrival_rate[windows[0]] += 1
            case_active[windows] += 1
            case_lead_time[windows[-1]].append((info['endTime'], info['caseDuration']))

            # event-level attributes
            if resource_attr is not None:
                for event in trace:
                    if event.get(resource_attr) is not None:
                        # get the relevant window index
                        windows = [i for i, x in enumerate(timeframe_timestamps) if
                                   x >= event[config.DEFAULT_TIMESTAMP_ATTR].timestamp()]
                        # get active resources
                        active_resource[windows[0]-1].append(event[resource_attr])

        # Active cases is always calculated since it is used for worm-up and cool-down phase detection
        if True:
            self.set_calc_feature(case_active, config.active_cases)

        if config.lead_time in self.metric_name_initial:
            self.calc_lead_time_main(case_lead_time, log_portion=None, feature_name='lead_time_00', ema=None)
            self.calc_lead_time_main(case_lead_time, log_portion=0.01, feature_name='lead_time_01', ema=None)
            self.calc_lead_time_main(case_lead_time, log_portion=0.03, feature_name='lead_time_03', ema=None)
            self.calc_lead_time_main(case_lead_time, log_portion=0.05, feature_name='lead_time_05', ema=None)
            #self.calc_lead_time_main(case_lead_time, log_portion=0.07, feature_name='lead_time_07', ema=None)

        if config.arrival_rate in self.metric_name_initial:
            self.set_calc_feature(case_arrival_rate, config.arrival_rate)

        #if resource_attr is not None and config.active_resources in self.metric_name_initial:
        if resource_attr is not None:
            active_resource_unique = [len(set(x)) for x in active_resource]
            self.set_calc_feature(active_resource_unique, "act_r_unique")
            active_resource_task = [len(x)/len(set(x)) if len(set(x)) > 0 else 0 for x in active_resource]
            self.set_calc_feature(active_resource_task, "act_r_prod")

        return None

    def calc_lt_window(self, case_lead_time):
        case_lead_time_avg = [
            sum([x[-1] for x in item]) / (len([x[-1] for x in item]) * self.timeframe_step) if len(item) > 0 else 0
            for item in
            case_lead_time]
        return case_lead_time_avg

    def set_calc_feature(self, feature_values, metric_key):
        data_df = pd.DataFrame(feature_values, index=self.timeframe[1:], columns=[metric_key])
        data_df.index.name = config.time
        setattr(self, metric_key, data_df)
        self.metric_name_calc.append(metric_key)
        return None


    def calc_lt_n_last(self, case_lead_time_sort, log_portion=0.03, ema=None):
        case_lead_time_sort_cum = [list(chain(*case_lead_time_sort[:i])) for i in range(len(case_lead_time_sort))]
        case_sum_per_window = [len([x[-1] for x in item]) if len(item) > 0 else 0 for item in case_lead_time_sort]
        n_last = int(len(self.log) * log_portion)
        case_lead_time_sort_cum_avg = []
        for i, period_relevant_cases in enumerate(case_lead_time_sort_cum):
            n_relevant = min(max(n_last, case_sum_per_window[i]), len(period_relevant_cases))
            #print(f"n_lat vs. cases finished in window: {n_last}, {case_sum_per_window[i]} -> {n_relevant}")
            period_relevant_cases_durations = [case[-1] for case in period_relevant_cases[-n_relevant:]]
            if period_relevant_cases_durations:
                period_data = pd.DataFrame(period_relevant_cases_durations)
                period_data_normalized = period_data / self.timeframe_step
                if ema is not None:
                    case_lead_time_sort_cum_avg.append(period_data_normalized.ewm(alpha=ema).mean().iloc[-1].values[0])
                else:
                    case_lead_time_sort_cum_avg.append(period_data_normalized.mean().values[0])
            else:
                case_lead_time_sort_cum_avg.append(0)

        return case_lead_time_sort_cum_avg


    def calc_lead_time_main(self, case_lead_time, feature_name, log_portion=None,  ema=None):
        case_lead_time_sort = [sorted(items, key=lambda x: x[0]) for items in case_lead_time]

        if log_portion is None:
            case_lead_time_calc = self.calc_lt_window(case_lead_time_sort)
        else:
            case_lead_time_calc = self.calc_lt_n_last(case_lead_time_sort, log_portion, ema)

        self.set_calc_feature(case_lead_time_calc, feature_name)

        return None




    def lead_time_new(self, case_lead_time, log_portions=[0.03], ema=0.6):

        case_lead_time_sort = [sorted(items, key=lambda x: x[0]) for items in case_lead_time]
        case_lead_time_sort_cum = []
        for i, window_items in enumerate(case_lead_time_sort):
            temp = list(chain(*case_lead_time_sort[:i]))
            case_lead_time_sort_cum.append(temp)

        for log_portion in log_portions:
            n_last = int(len(self.log) * log_portion)
            log_portion_str = str(log_portion).replace('.', '_')

            case_lead_time_sort_cum_avg = []
            case_lead_time_sort_cum_avg_original = []

            for period_relevant_cases in case_lead_time_sort_cum:
                period_relevant_cases_durations = [case[-1] for case in period_relevant_cases[-n_last:]]
                if period_relevant_cases_durations:
                    period_data = pd.DataFrame(period_relevant_cases_durations)
                    period_data_normalized = period_data / self.timeframe_step
                    case_lead_time_sort_cum_avg_original.append(period_data_normalized.mean().values[0])
                    case_lead_time_sort_cum_avg.append(period_data_normalized.ewm(alpha=ema).mean().iloc[-1].values[0])
                else:
                    case_lead_time_sort_cum_avg.append(0)
                    case_lead_time_sort_cum_avg_original.append(0)

            # Save n_last with ema before
            metric_key = f'lead_time_{log_portion_str}_{n_last}_ema_{ema}_before'
            data_df = pd.DataFrame(case_lead_time_sort_cum_avg, index=self.timeframe[1:], columns=[metric_key])
            data_df.index.name = config.time
            setattr(self, metric_key, data_df)
            self.metric_name_calc.append(metric_key)

            # Save n_last wo ema
            metric_key = f'lead_time_{log_portion_str}_{n_last}'
            data_df = pd.DataFrame(case_lead_time_sort_cum_avg_original, index=self.timeframe[1:], columns=[metric_key])
            data_df.index.name = config.time
            setattr(self, metric_key, data_df)
            self.metric_name_calc.append(metric_key)

            # Save n_last with ema after
            metric_key = f'lead_time_{log_portion_str}_{n_last}_ema_{ema}_after'
            data_df = pd.DataFrame(case_lead_time_sort_cum_avg_original, index=self.timeframe[1:], columns=[metric_key])
            data_df = data_df.ewm(alpha=ema).mean()
            data_df.index.name = config.time
            setattr(self, metric_key, data_df)
            self.metric_name_calc.append(metric_key)

            #case_lead_time_sort_cum_avg = [sum([x[-1] for x in item[-n_last:]]) / (
            #            len([x[-1] for x in item[-n_last:]]) * self.timeframe_step) if len(item) > 0 else 0 for item in
            #                               case_lead_time_sort_cum]


        return None

    def metrics_to_dataframe(self):

        data = pd.DataFrame()
        for key in self.metric_name_calc:
            data = pd.concat([data, getattr(self, key)], axis=1)

        data = data.rename_axis('factors', axis=1)
        setattr(self, 'data_df', data)

        return data


    def compute_case_level_features(self, feature_name, case_attr_name):

        # Initial outcome variable
        periods = [str(i) for i in range(len(self.timeframe[1:]))]
        outcome = {}
        for i in periods:
            outcome[str(i)] = dict()

        # Pre-processing
        case_info = case_statistics.get_cases_description(self.log)
        timeframe_timestamps = [x.timestamp() for x in self.timeframe]
        # Main loop
        count = 0
        for trace in tqdm(self.log, desc=f"Case-level feature calculations '{case_attr_name}'",
                          leave=False):
            info = case_info[trace.attributes['concept:name']]
            windows_start = [i for i, x in enumerate(timeframe_timestamps) if x >= info['startTime']][0]
            windows_end = [i for i, x in enumerate(timeframe_timestamps) if x >= info['endTime']][0]
            if feature_name.split('_')[1] == 'arr':
                windows = [windows_start]
            else:
                windows = [i for i in range(windows_start, windows_end)]
            try:
                attr_value = trace.attributes[case_attr_name]
                for window in windows:
                    if attr_value in outcome[str(window)]:
                        outcome[str(window)][attr_value] += 1
                    else:
                        outcome[str(window)][attr_value] = 1
            except:
                count += 1
                continue
        ratio = round(count / len(self.log) * 100, 2)
        print(f"Log {config.FILE_NAME}: trace attribute '{case_attr_name}' is not present in {ratio} % of traces")

        # Post-processing
        result = self.nest_dect_to_sorted_df(outcome)

        # Assigning values
        for attr, attr_v in result.iterrows():
            attr_name_created = feature_name + '_' + case_attr_name + '_' + attr.replace(' ', '_')
            data_df = pd.DataFrame(attr_v.values, index=self.timeframe[1:], columns=[attr_name_created])
            data_df.index.name = 'time'
            self.metric_name_calc.append(attr_name_created)
            setattr(self, attr_name_created, data_df)

        return None

    def nest_dect_to_sorted_df(self, dictionary: dict):

        outcome = pd.DataFrame(dictionary)
        outcome = outcome.fillna(0)
        outcome_pd_sort = outcome.loc[outcome.transpose().sum().sort_values(ascending=False).index]
        result = outcome_pd_sort[:3]
        #first_three_rows = outcome_pd_sort.head(3)
        #sum_of_remaining_rows = outcome_pd_sort.iloc[3:].sum().rename('other')
        #result_dataframe = pd.concat([first_three_rows, sum_of_remaining_rows.to_frame().T])

        return result