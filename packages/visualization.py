# This script stores visualization functions

import matplotlib.pyplot as plt
import pandas as pd
import packages.configurations as config

def plot_process_features(data: pd.DataFrame, title: str = 'Time series'):
    if config.PLOTTING == 'on':
        data.plot(subplots=True, legend=False, layout=(2, 2), figsize=(14, 6))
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

    # TODO:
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
    if config.PLOTTING == 'on':
        plt.show()
    plt.close()

    return None