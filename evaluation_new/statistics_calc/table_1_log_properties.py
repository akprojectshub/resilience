# This script calculates values for Table 1: Properties of the considered rea-live event logs

from pm4py.objects.log.obj import EventLog, Trace, EventStream

import sys
import pm4py
import numpy as np
import pandas as pd
from pm4py.algo.filtering.log.attributes import attributes_filter
from packages import utilities as util, configurations as config
from pm4py.statistics.traces.generic.log import case_statistics
import matplotlib.pyplot as plt
def create_latex_table(df, caption, label):

    # value_mapping = {
    #     'bpic_11_hospital_log.xes': 'bpic\_11',
    #     'bpic_12_load_approval_process.xes': 'bpic\_12',
    #     'bpic_13_closed_incidents.xes': 'bpic\_13\_CI',
    #     'bpic_14_service_desk_ia.xes': 'bpic\_14\_IA',
    #     'bpic_15_municipality_1.xes': 'bpic\_15\_M1',
    #     'bpic_15_municipality_2.xes': 'bpic\_15\_M2',
    #     'bpic_15_municipality_3.xes': 'bpic\_15\_M3',
    #     'bpic_15_municipality_4.xes': 'bpic\_15\_M4',
    #     'bpic_15_municipality_5.xes': 'bpic\_15\_M5',
    #     'bpic_17.xes': 'bpic\_17',
    #     'bpic_18.xes': 'bpic\_18',
    #     'bpic_19.xes': 'bpic\_19',
    #     'bpic_20_DomesticDeclarations.xes': 'bpic\_20\_DD',
    #     'bpic_20_InternationalDeclarations.xes': 'bpic\_20\_ID',
    #     'bpic_20_PermitLog.xes': 'bpic\_20\_P',
    #     'bpic_20_PrepaidTravelCost.xes': 'bpic\_20\_PTC',
    #     'bpic_20_RequestForPayment.xes': 'bpic\_20\_RP',
    #     'env_permit.xes': 'env\_permit',
    #     'help_desk.xes': 'help\_desk',
    #     'hospital_billing.xes': 'hospital\_billing',
    #     'traffic_fines.xes': 'traffic\_fines',
    #     'sepsis.xes': 'sepsis'
    # }
    df['Log ID'] = df['Log ID'].str.split('.').str[0]
    df['Period (wks)'] = df['Period (wks)'].round().astype(int)
    df['Lead time avg'] = df['Lead time avg'].round().astype(int)
    df['Lead time std'] = df['Lead time std'].round().astype(int)

    latex_table = df.to_latex(
        escape=False,
        index=False,
        column_format='cS[table-format=3.0]S[table-format=5.0]S[table-format=4.0]S[table-format=3.0]S[table-format=4.0]S[table-format=4.0]S[table-format=4.0]',
        caption=caption,
        label=label
    )

    print(latex_table)
    return None


def cal_event_log_statistics(log_path, log_name):
    # Load event log
    initial_event_log = util.load_log(log_path, log_name)

    # Calculate log period (in weeks)
    start = min(attributes_filter.get_attribute_values(initial_event_log, "time:timestamp").keys())
    end = max(attributes_filter.get_attribute_values(initial_event_log, "time:timestamp").keys())
    el_duration = round((end - start).total_seconds() / (60 * 60 * 24 * 7), 1)

    # Calculate number of events in the log
    event_n = 0
    for trace in initial_event_log:
        event_n += len(trace)

    # Calculate number of event classes
    event_classes_n = len(pm4py.get_event_attribute_values(initial_event_log, "concept:name"))
    # Calculate number of traces
    trace_n = len(initial_event_log)

    # Calculate number of variants
    variants_n = len(pm4py.get_variants(initial_event_log))
    # try:
    #     variants_n = len(pm4py.get_variants(initial_event_log))
    # except:
    #     variants_n = 0

    # Calculate the lead time average, standarad variation, and coifficinet of variation (in weeks)
    case_dur = case_statistics.get_cases_description(initial_event_log)
    case_durations = []
    for ca_id, case_info in case_dur.items():
        if case_info['caseDuration'] > 0:
            case_durations.append(case_info['caseDuration'])

    case_durations_weeks = [round(x / (60 * 60 * 24 * 7), 4) for x in case_durations]
    case_durations_weeks_mean = round(np.mean(case_durations_weeks), 2)
    case_durations_weeks_std = round(np.std(case_durations_weeks), 2)
    #case_durations_weeks_cv = round(case_durations_weeks_std / case_durations_weeks_mean, 2)

    # Prepare output
    values = [log_name, el_duration,
              event_n,
              event_classes_n,
              trace_n,
              variants_n,
              case_durations_weeks_mean,
              case_durations_weeks_std]

    columns = ['Log ID', 'Period (wks)', 'Num. of events', 'Event classes', 'Num. of traces', 'Trace variants', 'Lead time avg', 'Lead time std']
    results = pd.DataFrame([values], columns=columns)

    return results

def main(input_folder, output_folder, output_file_name):

    output_log_info = pd.DataFrame()

    #list_of_event_logs = util.load_event_log_names(input_folder)
    list_of_event_logs = util.load_event_log_names_new(input_folder)

    for log_path in list_of_event_logs:
        #if log_path.name == 'CoSeLoG M1.xes':
        print(f"WIP on {log_path}")
        results = cal_event_log_statistics(log_path.parent, log_path.name)
        output_log_info = pd.concat([output_log_info, results])
        output_log_info.to_csv(f'{output_folder}/{output_file_name}.csv', index=False)

    # Create a latex table
    #output_log_info = pd.read_csv(f'{output_folder}/{output_file_name}.csv')
    caption = "Properties of the considered real-life event logs."
    label = "tab:data_collection"
    create_latex_table(output_log_info, caption, label)

if __name__ == "__main__":

    input_folder = "../../" + config.DEFAULT_INPUT_DIR
    output_folder = "../results"

    # output_log_info = pd.read_csv(f'{output_folder}/dataset_properties.csv')
    # caption = "Properties of the considered real-life event logs."
    # label = "tab:data_collection"
    # create_latex_table(output_log_info, caption, label)


    main(input_folder, output_folder, 'dataset_properties')

    # Close the program
    sys.exit()



