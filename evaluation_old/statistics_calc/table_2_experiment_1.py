# This script calculates values for Table 2: Average value and standard deviation for each disruption and municipality


import pandas as pd
import sys
from packages import configurations as config
from packages import utilities as util
import evaluation_old.experiment_setups.experiment_1_setup as EXP_1

if __name__ == "__main__":
    config.DEFAULT_INPUT_DIR = "../../" + config.DEFAULT_INPUT_DIR
    config.DEFAULT_OUTPUT_DIR = "../results"
    config.INTERIM_USE = "../../" + config.INTERIM_USE

    config.FEATURES_P = EXP_1.FEATURES_P
    config.FEATURES_D = EXP_1.FEATURES_D
    config.FEATURES_A = EXP_1.FEATURES_A

    config.RESILIENCE_SCENARIO = {**config.FEATURES_D, **config.FEATURES_A, **config.FEATURES_P}


    list_of_event_logs = util.load_event_log_names()
    columns = ['Log name', 'feature', 'value_type', 'value']
    output_log_info = pd.DataFrame(columns=columns)

    for log_name, log_path in list_of_event_logs.items():

        M_ID = log_name[-5]
        config.PERCENTILE = EXP_1.SETUP[M_ID][0]
        config.WINDOW = EXP_1.SETUP[M_ID][1]

        # load event log
        data_initial = util.load_data(log_path, log_name)
        data_clean = util.data_clean_up(data_initial)
        data = util.remove_workup_and_cool_down_phases(data_clean, q_level=config.PERCENTILE)

        for column_name in data:
            values_avg = round(data[column_name].mean(), 2)
            values = [M_ID, column_name, 'avg', values_avg]
            output_log_info.loc[len(output_log_info)] = values
            values_std = round(data[column_name].std(), 2)
            values = [M_ID, column_name, 'std',values_std]
            output_log_info.loc[len(output_log_info)] = values
            values_cv = round(values_std / values_avg * 100, 2)
            values = [M_ID, column_name, 'cv', values_cv]
            output_log_info.loc[len(output_log_info)] = values

    output_log_info.to_csv(f'{config.DEFAULT_OUTPUT_DIR}/experiment_1_table_2_avg_sd_cv.csv', index=False)

    sys.exit()