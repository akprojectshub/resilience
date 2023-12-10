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
from pathlib import Path
from main import define_resilience_scenario

def select_designed_setting_per_log(path_to_results):
    df = pd.read_csv(path_to_results)
    # Replace the column names as needed
    columns_to_select = ['window', 'wucd', 'trend']

    # Group by 'log_name' and select unique combinations for specified columns
    unique_combinations = df.groupby('log_name')[columns_to_select].agg(lambda x: x.unique().tolist()).reset_index()

    # Create a list of lists to store the results
    settings_adj = []

    # Iterate over rows and create a list for each row
    for index, row in unique_combinations.iterrows():
        log_name = row.tolist()[0]
        window = row.tolist()[1][0]
        percentile = row.tolist()[2][0]
        trend = row.tolist()[3][0]
        settings_adj.append([log_name, window, percentile, trend])

    return settings_adj


if __name__ == "__main__":

    input_folder = "../../" + config.DEFAULT_INPUT_DIR
    config.INTERIM_CALC_DIR = Path("..", "..", config.INTERIM_CALC_DIR)
    output_folder = "../results"
    file_name = 'table_2_log_time_series_properties'

    resilience_scenario = define_resilience_scenario(None, None, None)

    # Extract optimal model parameters from the Experiment 2.1
    # Load approach results and employ optimal configurations from there
    approach_setting = select_designed_setting_per_log('../../output/experiment_2_1/results_ir_analysis.csv')

    df_all = pd.DataFrame()
    for setting in approach_setting:
        log_name, window, percentile, trend = setting

        # Load interim data
        path_to_log = Path(f"..\..\input\{log_name}")
        log_object = util.try_to_load_log_object(path_to_log, window, resilience_scenario)

        # Clean up the data
        data_clean = util.data_clean_up(log_object.metrics_df)

        # Apply WUCP
        data = util.remove_workup_and_cool_down_phases(data_clean, q_level=percentile)

        # Extract only features that are relevant for the scenario
        scenario_features = [value for inner_set in resilience_scenario.values() for value in inner_set]
        data = data[scenario_features]

        # For each feature, calculate mean, std, and cv
        means = data.mean()
        means.name = 'Avg'
        std_devs = data.std()
        std_devs.name = 'Std'
        coeff_of_variations = (std_devs / means)  # multiplying by 100 to get percentage
        coeff_of_variations.name = 'CV'
        df = pd.concat([means, std_devs, coeff_of_variations], axis=1)
        df = df.stack().reset_index()
        df['log_name'] = log_name.split('.')[0].replace('_','_M').split('_')[1]

        df.columns = ['Feature', 'Measure', 'Value', 'Log_name']
        df_all = pd.concat([df_all, df])

    # Rename values

    replacement_dict = {'arr_r': 'Case arrival',
                        'act_c': 'Active cases',
                        'act_r_unique': 'Avl. resources',
                        'lead_time_03': 'Lead time'}
    df_all['Feature'] = df_all['Feature'].replace(replacement_dict)

    # Transform the flat file to a paper format
    df_all = df_all.pivot_table(columns=['Feature', 'Measure'], index=['Log_name'], values=['Value'])
    df_all.columns = df_all.columns.droplevel(level=0)

    # TODO: reorder columns
    new_order = [
        ('Case arrival', 'Avg'),
        ('Case arrival', 'Std'),
        ('Case arrival', 'CV'),
        ('Active cases', 'Avg'),
        ('Active cases', 'Std'),
        ('Active cases', 'CV'),
        ('Avl. resources', 'Avg'),
        ('Avl. resources', 'Std'),
        ('Avl. resources', 'CV'),
        ('Lead time', 'Avg'),
        ('Lead time', 'Std'),
        ('Lead time', 'CV')]
    df_all = df_all[new_order]

    # Transform CV values from float to %
    df_all.loc[:, df_all.columns.get_level_values('Measure') == 'CV'] = df_all.loc[:, df_all.columns.get_level_values('Measure') == 'CV'].apply(
        lambda x: x.map('{:.0%}'.format))

    # Transform Avg and Std values to integers
    avg_columns = df_all.columns.get_level_values('Measure').isin(['Avg'])
    df_all.loc[:, avg_columns] = df_all.loc[:, avg_columns].round(1)

    std_columns = df_all.columns.get_level_values('Measure').isin(['Std'])
    df_all.loc[:, std_columns] = df_all.loc[:, std_columns].round(1)

    # Save dataframe to latex format
    output_file = Path("..", "results", "table_3_time_series_statistics.tex")
    df_all.to_latex(output_file, index=True)

    # Close the program
    sys.exit()



