# This script calculates values for Table 3: Average value per window, standard deviation, and coefficient of variation
# for each case type and municipality


import sys
import pm4py
from packages import configurations as config
from packages import utilities as util
from pm4py.statistics.traces.generic.log import case_statistics


if __name__ == "__main__":
    config.DEFAULT_INPUT_DIR = "../../" + config.DEFAULT_INPUT_DIR
    config.DEFAULT_OUTPUT_DIR = "../results"
    config.INTERIM_CALC = "../../" + config.INTERIM_CALC

    master_log = pm4py.objects.log.obj.EventLog()

    list_of_event_logs = util.load_event_log_names()
    for log_name, log_path in list_of_event_logs.items():
        event_log = util.load_log(log_path, log_name)
        case_info = case_statistics.get_cases_description(event_log)

        log_id = 'M' + log_name[-5:-4]
        trace_id = 1
        for trace in event_log:
            trace.attributes['log_id'] = log_id
            trace.attributes['trace_id'] = str(trace_id)
            trace.attributes['log_trace_id'] = log_id + '_' + str(trace_id)
            trace.attributes['lead_time_total_sec'] = case_info[trace.attributes['concept:name']]['caseDuration']
            master_log.append(trace)
            trace_id += 1

    # Convert to a dataframe
    master_log_df = pm4py.convert_to_dataframe(master_log)

    # # 1. Select most common case types across all logs
    # sum_total = master_log_df.groupby(['case:parts'])['case:log_trace_id'].nunique().sort_values(ascending=False).sum()
    # most_common_overall_application_types = master_log_df.groupby(['case:parts'])['case:log_trace_id'].nunique().sort_values(ascending=False)
    # most_common_overall_application_types = round(most_common_overall_application_types / sum_total * 100, 2)
    #
    # print(f"Caclulated the most common application types overall all municipalities")
    # print(most_common_overall_application_types[:10])
    # most_common_overall_application_types.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/most_common_overall_application_types.csv', index=True)
    # print()

    # 2. Select most common case types per municipality
    master_log_df_grouped = master_log_df.groupby(['case:log_id', 'case:parts']).agg({'case:log_trace_id': 'nunique'})
    group_sums = master_log_df_grouped['case:log_trace_id'].groupby('case:log_id', group_keys=False).sum()
    most_common_types_per_m = master_log_df_grouped['case:log_trace_id'].groupby('case:log_id', group_keys=False).nlargest(3)
    most_common_types_per_m = most_common_types_per_m / group_sums
    most_common_types_per_m = round(most_common_types_per_m * 100, 2)

    #print(f"Calculated the most common application types per each municipalities")
    #print(most_common_types_per_m)
    #most_common_types_per_m.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/most_common_application_types_per_municipality.csv', index=True)
    #print()

    case_type_lead_time = master_log_df.groupby(['case:log_id', 'case:parts']).agg({'case:lead_time_total_sec': 'mean'})
    case_type_lead_time = round(case_type_lead_time / (7*24*60*60),2)

    ct_lt_common = case_type_lead_time.merge(most_common_types_per_m, on=['case:log_id', 'case:parts'], how='right')
    print(f"Calculated avg. lead time and frequency of the most common application types")
    print(ct_lt_common)
    ct_lt_common.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_2_table_3_avg_freq.csv', index=True)
    print()

    sys.exit()