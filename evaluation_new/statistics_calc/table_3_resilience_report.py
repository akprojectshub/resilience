import pandas as pd
from pathlib import Path


def raw_data_formatting(input_file, output_file):
    # Load CSV into DataFrame
    df = pd.read_csv(input_file)

    # Define data scope
    columns_in_scope = ['log_name', 'impulse_feature', 'time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    df_scope = df[columns_in_scope].copy(deep=True)

    # Rename column
    df_scope['log_name'] = df_scope['log_name'].str.split('.').str[0].str.replace('_', '_M').str.split('_').str[1]

    # Rename column values
    replacement_dict = {'arr_r': 'Increase in case arrival',
                        'act_c': 'Increase in active cases',
                        'act_r_unique': 'Decrease in avl. resources'}
    df_scope['impulse_feature'] = df_scope['impulse_feature'].replace(replacement_dict)

    # Adjust the response effect based on whether the impulse increases or decreases
    df_scope['maximum_impact'] = df_scope.apply(lambda row: row['maximum_impact'] * -1 if 'decrease' in row['impulse_feature'].lower() else row['maximum_impact'], axis=1)
    df_scope['cum_loss'] = df_scope.apply(lambda row: row['cum_loss'] * -1 if 'decrease' in row['impulse_feature'].lower() else row['cum_loss'], axis=1)

    # TODO: keep only positive values that increase the lead time
    print()


    # Round float values
    df_scope[['maximum_impact', 'cum_loss']] = df_scope[['maximum_impact', 'cum_loss']].round(1)

    # Transform the table
    values = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    pivot_df = df_scope[columns_in_scope].pivot_table(columns=['impulse_feature', 'log_name'], values=values)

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

    # Set integer values
    sorted_pivot_df.loc['time_to_impact'] = sorted_pivot_df.loc['time_to_impact'].astype(int).map("{:.0f}".format)
    sorted_pivot_df.loc['recovery_time'] = sorted_pivot_df.loc['recovery_time'].astype(int).map("{:.0f}".format)

    # Reset index and save the latex table
    sorted_pivot_df.reset_index(inplace=True)
    sorted_pivot_df.to_latex(output_file, index=False)

    return None


if __name__ == "__main__":
    # Input and output folders
    input_file = Path("..", "..", "output", "results_ir_analysis.csv")
    output_file = Path("..", "results", "table_3_resilience_report_lt03_W_adj.tex")

    # Ensure output folder exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Process CSV
    raw_data_formatting(input_file, output_file)
