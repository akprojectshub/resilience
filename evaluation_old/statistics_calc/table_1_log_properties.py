# This script calculates values for Table 1: Properties of the considered rea-live event logs


import sys
import pm4py
import numpy as np
import pandas as pd
from pm4py.algo.filtering.log.attributes import attributes_filter
from packages import utilities as util, configurations as config
from pm4py.statistics.traces.generic.log import case_statistics

if __name__ == "__main__":

    config.DEFAULT_INPUT_DIR = "../../" + config.DEFAULT_INPUT_DIR
    config.DEFAULT_OUTPUT_DIR = "../results"
    config.INTERIM_USE = "../../" + config.INTERIM_USE

    import evaluation_old.experiment_setups.experiment_1_setup as EXP_1

    config.FEATURES_P = EXP_1.FEATURES_P
    config.FEATURES_D = EXP_1.FEATURES_D
    config.FEATURES_A = EXP_1.FEATURES_A

    columns = ['Log ID', 'Period (wks)', 'Events', 'Event classes', 'Traces', 'Variants', 'LT_avg', 'LT_std', 'LT_cv']
    output_log_info = pd.DataFrame()


    list_of_event_logs = util.load_event_log_names()
    for log_name, log_path in list_of_event_logs.items():

        # Load event log
        initial_event_log = util.load_log(log_path, log_name)

        # Calculate log period (in weeks)
        start = min(attributes_filter.get_attribute_values(initial_event_log, "time:timestamp").keys())
        end = max(attributes_filter.get_attribute_values(initial_event_log, "time:timestamp").keys())
        el_duration = round((end - start).total_seconds()/(60*60*24*7), 1)

        # Calculate number of events in the log
        event_n = 0
        for trace in initial_event_log:
            event_n += len(trace)

        # Calculate number of event classes
        event_classes_n = len(pm4py.get_event_attribute_values(initial_event_log, "concept:name"))
        # Calculate number of traces
        trace_n = len(initial_event_log),

        # Calculate number of variants
        variants_n = len(pm4py.get_variants_as_tuples(initial_event_log))

        # Calculate the lead time average, standarad variation, and coifficinet of variation (in weeks)
        case_dur = case_statistics.get_cases_description(initial_event_log)
        case_durations = []
        for ca_id, case_info in case_dur.items():
            if case_info['caseDuration'] > 0:
                case_durations.append(case_info['caseDuration'])

        case_durations_weeks = [round(x / (60 * 60 * 24 * 7), 4) for x in case_durations]
        case_durations_weeks_mean = round(np.mean(case_durations_weeks), 2)
        case_durations_weeks_std = round(np.std(case_durations_weeks), 2)
        case_durations_weeks_cv = round(case_durations_weeks_std / case_durations_weeks_mean, 2)

        # Prepare output
        values = [log_name, el_duration,
                  event_n,
                  event_classes_n,
                  trace_n,
                  variants_n,
                  case_durations_weeks_mean,
                  case_durations_weeks_std,
                  case_durations_weeks_cv]

        results = pd.DataFrame([values], columns=columns)
        output_log_info = pd.concat([output_log_info, results])

    output_log_info.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/table_1_log_properties.csv', index=False)
    output_log_info.head()

    # Close the program
    sys.exit()