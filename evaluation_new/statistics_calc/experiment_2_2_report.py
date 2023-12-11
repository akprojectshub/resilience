import pandas as pd
from pathlib import Path
from packages.utilities import load_event_log_names_new, load_log_new
import packages.configurations as config
from pm4py.statistics.traces.generic.log import case_statistics

def new_column_value_time_to_impact(row):
    if "Increase" in row['impulse_feature']:
        return row['upper_' + 'time_to_impact']
    else:
        return row['lower_' + 'time_to_impact']  # You can set a default value or handle other conditions

def new_column_value_recovery_time(row):
    if "Increase" in row['impulse_feature']:
        return row['upper_' + 'recovery_time']
    else:
        return row['lower_' + 'recovery_time']

def new_column_value_maximum_impact(row):
    if "Increase" in row['impulse_feature']:
        return row['upper_' + 'maximum_impact']
    else:
        return -row['lower_' + 'maximum_impact']

def new_column_value_cum_loss(row):
    if "Increase" in row['impulse_feature']:
        return row['upper_' + 'cum_loss']
    else:
        return -row['lower_' + 'cum_loss']

        # Define your custom function to determine the value based on the string
def your_custom_function(cell_value, df, condition_column, value_column):
    if "Increase" in cell_value:
        # Return the value from another column based on your condition
        return df.loc[df[condition_column] == cell_value, 'upper_' + value_column].values[0]
    else:
        # Return a default value or handle other cases
        return -df.loc[df[condition_column] == cell_value, 'lower_' + value_column].values[0]


def raw_data_formatting(input_file, output_file):
    # Load CSV into DataFrame
    df = pd.read_csv(input_file)

    # Define data scope
    columns_in_scope = ['log_name', 'impulse_feature', '_time_to_impact', '_recovery_time', '_maximum_impact', '_cum_loss']
    df_scope = df[df.columns[df.columns.str.contains('|'.join(columns_in_scope))]].copy(deep=True)

    # Rename column
    df_scope['log_name'] = df_scope['log_name'].str.split('.').str[0].str.replace('_', '_M').str.split('_').str[1]

    # Rename values in the column impulse_feature
    df_scope['impulse_feature'] = df_scope['impulse_feature'].apply(
        lambda x: x[len("act_c_types_parts_"):] if x.startswith("act_c_types_parts_") else x)

    # Rename column values
    replacement_dict = {'Bouw': 'Increase A',
                        'Kap': 'Increase B',
                        'Milieu_(vergunning)': 'Increase C',
                        'Bouw,Handelen_in_strijd_met_regels_RO': 'Increase D',
                        'Handelen_in_strijd_met_regels_RO': 'Increase E'}
    df_scope['impulse_feature'] = df_scope['impulse_feature'].replace(replacement_dict)

    # Define resilience measures based on whether the feature is increased or decreased
    # If increased: we take the Time-to-impact, recovery time, and max impact from the upper values
    # If decreased: we take the Time-to-impact, recovery time, and max impact from the lower values (note max. impact is taken with the negative sign)
    df_scope['time_to_impact'] = df_scope.apply(new_column_value_time_to_impact, axis=1)
    df_scope['recovery_time'] = df_scope.apply(new_column_value_recovery_time, axis=1)
    df_scope['maximum_impact'] = df_scope.apply(new_column_value_maximum_impact, axis=1)
    df_scope['cum_loss'] = df_scope.apply(new_column_value_cum_loss, axis=1)

    # Remove the word increase from the values of the column 'impulse_feature'
    df_scope['impulse_feature'] = df_scope['impulse_feature'].str.replace('Increase ', '')

    # Round float values
    df_scope[['maximum_impact', 'cum_loss']] = df_scope[['maximum_impact', 'cum_loss']].round(1)

    # Transform the table
    values = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    pivot_df = df_scope.pivot_table(columns=['log_name', 'impulse_feature'], values=values)

    # Sort rows
    sort_columns = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    sorted_pivot_df = pivot_df.reindex(sort_columns, axis=0)

    # Set value format
    sorted_pivot_df.loc['time_to_impact'] = sorted_pivot_df.loc['time_to_impact'].astype(int).map("{:.0f}".format)
    sorted_pivot_df.loc['recovery_time'] = sorted_pivot_df.loc['recovery_time'].astype(int).map("{:.0f}".format)
    sorted_pivot_df.loc['cum_loss'] = sorted_pivot_df.loc['cum_loss'].astype(int).map("{:.0f}".format)

    # Rename index
    index_mapping = {'time_to_impact': 'Time-to-impact', 'recovery_time': 'Recovery time', 'maximum_impact': 'Max. deviation', 'cum_loss': 'Cum. perf. loss'}
    sorted_pivot_df = sorted_pivot_df.rename(index=index_mapping)

    # Reset index and save the latex table
    sorted_pivot_df.reset_index(inplace=True)
    sorted_pivot_df.to_latex(output_file, index=False)

    return None


def calc_trace_frequency_and_avg_lead_time_per_case_time(output_file_stat):

    all_results = pd.DataFrame()
    # load event log
    log_paths = load_event_log_names_new(Path("..", "..", config.DEFAULT_INPUT_DIR))
    for log_path in log_paths:
        # Load event log
        event_log = load_log_new(log_path)

        # Get municipality id
        log_id = log_path.name.split('.')[0].split('_')[1]

        # Get relevant case types
        relevant_case_types = config.CASE_TYPES[log_id]

        # Get case duration statistics
        case_info = case_statistics.get_cases_description(event_log)

        # Search for the relevant cases:
        results = {key: [0, 0] for key in relevant_case_types}
        for trace in event_log:
            if 'parts' in trace.attributes and trace.attributes['parts'] in relevant_case_types:
                trace_id = trace.attributes['concept:name']
                trace_duration_seconds = case_info[trace_id]['caseDuration']
                duration_in_half_month = 30 * 24 * 60 * 60 / 2
                trace_duration_in_half_month = trace_duration_seconds / duration_in_half_month
                results[trace.attributes['parts']][0] += trace_duration_in_half_month
                results[trace.attributes['parts']][1] += 1

        case_lead_time = {key: round(value[0] / value[1], 0) for key, value in results.items()}
        case_frequency = {key: round(value[1] / len(event_log) *100, 0) for key, value in results.items()}
        df = pd.DataFrame.from_dict({'case_lead_time': case_lead_time, 'case_frequency': case_frequency})
        df = df.reset_index().rename(columns={'index': 'Case_type'})
        df['log_name'] = 'M'+str(log_id)
        all_results = pd.concat([all_results, df])


    pivot_df = all_results.pivot_table(columns=['log_name', 'Case_type'], values=['case_frequency', 'case_lead_time'])
    # Rename index
    index_mapping = {'case_frequency': 'Case frequency', 'case_lead_time': 'Avg. lead time'}
    sorted_pivot_df = pivot_df.rename(index=index_mapping)
    sorted_pivot_df = sorted_pivot_df.astype(int).applymap("{:.0f}".format)

    # Reorder columns
    new_order = [
            ('M1',                                  'Bouw'),
            ('M1',                                   'Kap'),
            ('M1',                   'Milieu (vergunning)'),
            ('M2',                                  'Bouw'),
            ('M2',                                   'Kap'),
            ('M2',                   'Milieu (vergunning)'),
            ('M3',                                  'Bouw'),
            ('M3',                                   'Kap'),
            ('M3', 'Bouw,Handelen in strijd met regels RO'),
            ('M4',                                  'Bouw'),
            ('M4',                                   'Kap'),
            ('M4',      'Handelen in strijd met regels RO'),
            ('M5',                                  'Bouw'),
            ('M5',                                   'Kap'),
            ('M5', 'Bouw,Handelen in strijd met regels RO')
            ]
    sorted_pivot_df = sorted_pivot_df[new_order]
    sorted_pivot_df.reset_index(inplace=True)
    sorted_pivot_df.to_latex(output_file_stat, index=False)



if __name__ == "__main__":
    # Input and output folders
    input_file = Path("..", "..", "output", "results_ir_analysis.csv")
    output_file = Path("..", "results", "experiment_2_2_SM.tex")
    output_file_stat = Path("..", "results", "experiment_2_2_SM_stat.tex")

    # Ensure output folder exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Calculate statistic per log and case type
    #calc_trace_frequency_and_avg_lead_time_per_case_time(output_file_stat)

    # Process CSV
    raw_data_formatting(input_file, output_file)
