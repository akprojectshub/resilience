import pandas as pd
from pathlib import Path

# Function to format the DataFrame
def format_dataframe(df):
    # Remove xes from log names
    df['log_name'] = df['log_name'].str.split('.').str[0]

    # Capitalize column names
    df.columns = df.columns.str.capitalize()

    # Sort the DataFrame
    df = df.sort_values(["Log_name", "Measures"], ascending=[True, False])

    # Convert numeric columns to percentages
    numeric_columns = df.select_dtypes(include=['number']).columns
    df[numeric_columns] *= 100

    # Calculate average values and standard deviations
    avg_values = df.groupby("Measures").mean().reset_index()
    avg_values.insert(0, 'Log_name',  'Avg.')
    std_devs = df.groupby("Measures").std().reset_index()
    std_devs.insert(0, 'Log_name',  'Std.')

    # Concatenate the average values and standard deviations to the DataFrame
    df = pd.concat([df, avg_values[avg_values['Measures'] == 'MPE']], ignore_index=True)
    df = pd.concat([df, std_devs[avg_values['Measures'] == 'MPE']], ignore_index=True)
    df = pd.concat([df, avg_values[avg_values['Measures'] == 'MAPE']], ignore_index=True)
    df = pd.concat([df, std_devs[avg_values['Measures'] == 'MAPE']], ignore_index=True)

    # Round numeric columns
    df = df.round(0)

    # Set values as int
    df[numeric_columns] = df[numeric_columns].astype(int)

    # Export DataFrame as LaTeX table
    #df.to_latex(output_file, index=False, formatters={col: lambda x: f'({x:.1f})' if x < 0 else f'{x:.1f}' for col in numeric_columns})
    df.to_latex(output_file, index=False)

    return df

# Function to load CSV, format DataFrame, and export as LaTeX table
def process_csv(input_file, output_file):
    # Load CSV into DataFrame
    df = pd.read_csv(input_file)

    # Select configuration
    data_split = df["data_split"] == 0.7
    exp_smoothing = df["exp_smoothing"] == 0.8
    only_base_feature = df["only_base_feature"] == False
    sub_df = df[data_split & exp_smoothing & only_base_feature].drop(columns=["data_split", "exp_smoothing", "only_base_feature"])

    # Select evaluation measures
    measures = ['MPE', 'MAPE']
    condition_measures = df["Measures"].isin(measures)
    sub_df = sub_df[condition_measures]

    # Excluding logs
    exclude_values = ['Sepsis', 'BPIC12', 'CoSeLoG', 'BPIC18', 'Traffic fine', 'BPIC20']
    #condition_logs = ~sub_df["log_name"].isin(exclude_values)
    condition_logs = ~sub_df["log_name"].str.startswith(tuple(exclude_values))
    sub_df = sub_df[condition_logs]


    # Apply formatting function
    sub_df_formatted = format_dataframe(sub_df)

    print(f"DataFrame formatted and exported to {output_file}")

if __name__ == "__main__":
    # Input and output folders
    input_file = Path("..", "..", "output", "main_results_bpic20_intersect", "results_forecast_accuracy.csv")

    output_file = Path("..", "results", "table_2_forecast_accuracy.tex")

    # Ensure output folder exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Process CSV
    process_csv(input_file, output_file)
