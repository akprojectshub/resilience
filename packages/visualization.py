# This script stores visualization functions

import matplotlib.pyplot as plt
import pandas as pd
import packages.configurations as config
from scipy import stats
from pathlib import Path

def plot_process_features_and_disruption_thresholds(data, log_name, window, percentile=None, significance=None):

    features = data.columns.values.tolist()
    #features = [item for item in features if item.startswith('lead_time')]

    fig, axes = plt.subplots(nrows=len(features)//2+1, ncols=2, figsize=(10, 8))
    for i, feature in enumerate(features):
        # Calculate Z-scores
        z_scores = stats.zscore(data[feature])
        # Determine subplot position
        row = i // 2
        col = i % 2
        # Plot
        axes[row, col].plot(z_scores)
        axes[row, col].axhline(y=0, color='g', linestyle='-', label='Expected value')
        if significance:
            axes[row, col].axhline(y=significance, color='r', linestyle='--', label='Threshold')
            axes[row, col].axhline(y=-significance, color='r', linestyle='--', label='Threshold')
        axes[row, col].set_title(f'Z-score for {feature} values')

    file_name = f'{log_name}_z_score_{significance}_window_{window}_wucd_{percentile}'
    fig.suptitle(file_name, fontsize=16)

    plt.tight_layout()

    output_path = Path(config.DEFAULT_OUTPUT_DIR) / f'{file_name}.pdf'
    plt.savefig(output_path)

    # Show the plots
    if config.PLOTTING:
        plt.show()

    return None

def plot_process_subfeatures(df, file_name, window=None):
    # Plot each column in a 2x2 subplot grid
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 8))

    for i, column in enumerate(df.columns):
        row = i // 2  # Calculate the row index
        col = i % 2  # Calculate the column index
        df[column].plot(ax=axes[row, col])
        axes[row, col].set_title(column)
    file_name = f'{file_name}_window_{window}'

    fig.suptitle(file_name, fontsize=16)

    plt.tight_layout()  # Adjust layout for better spacing
    plt.show()
    return None


def plot_process_features(data: pd.DataFrame, title: str = 'Time series'):
    if config.PLOTTING:
        data.plot(subplots=True, legend=True, layout=(2, 2), figsize=(14, 6))
        plt.title(f"{title}")
        plt.show()

    return None

def plot_IRF_running_example_bpi_15_5(temp, model_opt, kpi_index):

    temp_t = temp.T[:50]
    temp_t.columns = model_opt.names[0:kpi_index]

    # define colors to use bpi15_5
    col1 = 'steelblue'

    # define subplots
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(temp_t.index, temp_t.act_c, color=col1)
    ax.set_xlabel('Time (in weeks)', fontsize=18)
    ax.set_ylabel('Lead time deviation (in weeks)', fontsize=18)
    plt.rcParams.update({'font.size': 16})
    #plt.title("Lead time robustness", fontsize=16)
    plt.plot(temp_t.index, [0] * len(temp_t.index), linestyle='--', color='black')
    plt.show()

    return None

def plot_warm_up_and_cool_down_phases(data_initial, data):

    if config.FILE_NAME == 'helpdesk_log.xes':

        data.rename(columns={'arr_r': 'Arrived cases',
                         'act_c': 'Active cases',
                         'act_r': 'Active resources',
                         'lead_time': 'Lead time'}, inplace=True)
        cols = ['Arrived cases', 'Active cases', 'Active resources', 'Lead time']
        #[['Arrived cases', 'Active resource profiles', 'Lead time']].plot(subplots=True, figsize=(12, 10), legend=False)
        data = data[cols]
        data.plot(subplots=True, figsize=(6, 6), legend=False)
        plt.xlabel('Time')
        plt.show()
        plt.close()
    return None

def model_diagnostic_plot(data_initial, data, data_opt, model_opt, plot_show: str = 'off'):
    # plots
    data_initial.plot(subplots=True)
    plt.title("Initial features")
    plt.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_features_initial.pdf')
    if plot_show == 'on':
        plt.show()
    else:
        plt.close()

    data.plot(subplots=True)
    plt.title("Features after warm-up and clean-up detection")
    plt.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_features_after_wc_phases.pdf')
    if plot_show == 'on':
        plt.show()
    else:
        plt.close()

    data_opt.plot(subplots=True)
    plt.title("Features used in the model")
    plt.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_features_model.pdf')
    if plot_show == 'on':
        plt.show()
    else:
        plt.close()

    coefficient = model_opt.summary()
    with open(f"{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_model_summary.txt", "w") as text_file:
        text_file.write(str(coefficient))

    model_opt.plot_acorr()
    plt.title("Residual autocorrelation plots")
    plt.savefig(f'{config.DEFAULT_OUTPUT_DIR}/{config.FILE_NAME}_diagnostics_res_accor.pdf')
    if plot_show == 'on':
        plt.show()
    else:
        plt.close()

    return None

def plot_time_series(data, plot_name: str = 'plot_name'):
    #full_column_name = [value[0] for key, value in config.METRICS.items() if key in data.columns]
    full_column_name = list(data.columns)
    n = round(len(data.columns) / 2) + 1
    data.plot(subplots=True, figsize=(15, round(2*n)), title=full_column_name, layout=(n, 2))
    data.plot(subplots=True, figsize=(15, round(2*n)), title=full_column_name)

    plt.tight_layout()
    plt.suptitle(f'{plot_name}')  # or plt.suptitle('Main title')
    plt.savefig(f'{config.DEFAULT_OUTPUT_DIR}/plot_{config.FILE_NAME}_{plot_name}.pdf', bbox_inches='tight')
    if config.PLOTTING:
        plt.show()
    plt.close()

    return None