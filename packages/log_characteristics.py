# This script calculates characteristics of the event log(s) in the folder "INPUT"
# The script is used to obtain table 1 in the evaluation section of the paper
# 08.11.2022, Alexander Kraus

from packages import utilities as util, configuration as config
from pm4py.statistics.traces.generic.log import case_statistics
import numpy as np
from pm4py.algo.filtering.log.attributes import attributes_filter
import pandas as pd
import sys
from tqdm import tqdm
from pm4py import filter_variants_top_k as filter_variants_top_k
from pm4py import get_variants as get_variants_as_tuples


if __name__ == "__main__":

    config.DEFAULT_INPUT_DIR = "../" + config.DEFAULT_INPUT_DIR
    config.DEFAULT_OUTPUT_DIR = "../" + config.DEFAULT_OUTPUT_DIR
    config.INTERIM_CALC = "../" + config.INTERIM_CALC

    list_of_event_logs = util.load_event_log_names()
    columns = ['Log name',
               'Time span (in days)',
               'Number of events',
               'Number of event classes',
               'Number of cases',
               'Number of unique traces']
    output_log_info = pd.DataFrame()

    for log_name, log_path in list_of_event_logs.items():

        count_traces = 0
        count_events = 0
        event_classes = set()
        timestamps = []

        initial_event_log = util.load_log(log_path, log_name)
        for case in initial_event_log:
            count_traces += 1
            for event in case:
                count_events += 1
                event_classes.add(event['concept:name'])
                timestamps.append(event['time:timestamp'])

        count_event_classes = len(event_classes)
        min_timestamps = min(timestamps)
        max_timestamps = max(timestamps)
        time_span = max_timestamps - min_timestamps
        variants = get_variants_as_tuples(initial_event_log)

        values = [log_name,
                  time_span,
                  count_events,
                  count_event_classes,
                  count_traces,
                  len(variants.keys())]
        values_df = pd.DataFrame(values)
        output_log_info = pd.concat([output_log_info, values_df.transpose()], ignore_index=True)

    output_log_info.columns=columns

    output_log_info.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/output_log_info.csv', index=False)

    # Close the program
    sys.exit()




