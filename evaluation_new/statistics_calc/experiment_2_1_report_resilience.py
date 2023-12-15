import pandas as pd
from pathlib import Path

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

    # Rename column values
    replacement_dict = {'arr_r': 'Increase in case arrival',
                        'act_c': 'Increase in active cases',
                        'act_r_unique': 'Decrease in avl. resources'}
    df_scope['impulse_feature'] = df_scope['impulse_feature'].replace(replacement_dict)

    # Define resilience measures based on whether the feature is increased or decreased
    # If increased: we take the Time-to-impact, recovery time, and max impact from the upper values
    # If decreased: we take the Time-to-impact, recovery time, and max impact from the lower values (note max. impact is taken with the negative sign)
    df_scope['time_to_impact'] = df_scope.apply(new_column_value_time_to_impact, axis=1)
    df_scope['recovery_time'] = df_scope.apply(new_column_value_recovery_time, axis=1)
    df_scope['maximum_impact'] = df_scope.apply(new_column_value_maximum_impact, axis=1)
    df_scope['cum_loss'] = df_scope.apply(new_column_value_cum_loss, axis=1)

    # Cum loss is defined as the sum of upper and lower cum-loss values
    #df_scope['cum_loss'] = df_scope['upper_cum_loss'] + df_scope['lower_cum_loss']
    #df_scope['cum_loss'] = df['cum_loss']

    # Round float values
    df_scope[['maximum_impact', 'cum_loss']] = df_scope[['maximum_impact', 'cum_loss']].round(1)

    # Transform the table
    values = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    pivot_df = df_scope.pivot_table(columns=['impulse_feature', 'log_name'], values=values)

    # Sort rows
    sort_columns = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    sorted_pivot_df = pivot_df.reindex(sort_columns, axis=0)

    # Sort columns
    new_order = [('Increase in case arrival', 'M1'),
                 ('Increase in case arrival', 'M2'),
                 ('Increase in case arrival', 'M3'),
                 ('Increase in case arrival', 'M4'),
                 ('Increase in case arrival', 'M5'),
                 ('Increase in active cases', 'M1'),
                 ('Increase in active cases', 'M2'),
                 ('Increase in active cases', 'M3'),
                 ('Increase in active cases', 'M4'),
                 ('Increase in active cases', 'M5'),
                 ('Decrease in avl. resources', 'M1'),
                 ('Decrease in avl. resources', 'M2'),
                 ('Decrease in avl. resources', 'M3'),
                 ('Decrease in avl. resources', 'M4'),
                 ('Decrease in avl. resources', 'M5')]
    sorted_pivot_df = sorted_pivot_df[new_order]

    # Rescale semi-month to weeks by multiplying all values by 2
    # This step is only relevant if the results are calculated in semi-months (for paper Table 3 only)
    #sorted_pivot_df = sorted_pivot_df * 2

    # Set value format
    sorted_pivot_df.loc['time_to_impact'] = sorted_pivot_df.loc['time_to_impact'].astype(int).map("{:.0f}".format)
    sorted_pivot_df.loc['recovery_time'] = sorted_pivot_df.loc['recovery_time'].astype(int).map("{:.0f}".format)

    # Rename index
    index_mapping = {'time_to_impact': 'Time-to-impact', 'recovery_time': 'Recovery time', 'maximum_impact': 'Max. deviation', 'cum_loss': 'Cum. perf. loss'}
    sorted_pivot_df = sorted_pivot_df.rename(index=index_mapping)

    # Reset index and save the latex table
    sorted_pivot_df.reset_index(inplace=True)
    sorted_pivot_df.to_latex(output_file, index=False)

    return None


if __name__ == "__main__":
    # Input and output folders
    #input_file = Path("..", "..", "output", "experiment_2_1", "results_ir_analysis.csv")
    input_file = Path("..", "..", "output", "experiment_2_2", "results_ir_analysis.csv")
    #output_file = Path("..", "results", "table_3_resilience_report_lt03_SM_tol_0.10.tex")
    output_file = Path("..", "results", "experiment_2_2_W.tex")

    # Ensure output folder exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Process CSV
    raw_data_formatting(input_file, output_file)
