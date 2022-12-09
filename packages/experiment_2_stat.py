
from packages import utilities as util, configuration as config
from pm4py.statistics.traces.generic.log import case_statistics
import numpy as np
from pm4py.algo.filtering.log.attributes import attributes_filter
import pandas as pd
import sys
from tqdm import tqdm
from packages import process_features as pf
from packages import configuration as config
from packages import utilities as util
#from pm4py.objects.log.obj.EventLog
import pm4py

    feature_relevant_1 = ['Bouw', 'cl_act_c_parts_Kap',
                          'cl_act_c_parts_Milieu_(vergunning)']
    feature_relevant_2 = ['Bouw', 'cl_act_c_parts_Kap',
                          'cl_act_c_parts_Milieu_(vergunning)']
    feature_relevant_3 = ['Bouw', 'cl_act_c_parts_Kap',
                        'cl_act_c_parts_Bouw,Handelen_in_strijd_met_regels_RO']
    feature_relevant = ['Bouw', 'cl_act_c_parts_Kap',
                        'cl_act_c_parts_Handelen_in_strijd_met_regels_RO']
    feature_relevant_5 = ['lead_time', 'cl_act_c_parts_Bouw',
                          'cl_act_c_parts_Bouw,Handelen_in_strijd_met_regels_RO', 'cl_act_c_parts_Kap']
else:
    feature_relevant = []
    print("ERROR")

if __name__ == "__main__":
    config.DEFAULT_INPUT_DIR = "../" + config.DEFAULT_INPUT_DIR
    config.DEFAULT_OUTPUT_DIR = "../" + config.DEFAULT_OUTPUT_DIR
    config.INTERIM_CALC = "../" + config.INTERIM_CALC

    master_log = pm4py.objects.log.obj.EventLog()

    list_of_event_logs = util.load_event_log_names()


    for log_name, log_path in list_of_event_logs.items():
        event_log = util.load_log(log_path, log_name)
        case_info = case_statistics.get_cases_description(event_log)
