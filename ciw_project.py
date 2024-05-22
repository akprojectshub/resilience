import ciw
import matplotlib.pyplot as plt
import random
import networkx as nx
import numpy as np
import pandas as pd
from packages.axillary_classes import IRAfields, ResilienceScenarioSets
from main import model_adequacy_check, optimal_model_selection
from statsmodels.tsa.api import VAR
import itertools
from packages.axillary_classes import Diagnostics
from sklearn.metrics import r2_score
from packages.utilities import get_opt_model, get_opt_model_data_before, get_opt_model_data_after
from packages.impulse_response_analysis import get_irf_analysis, set_feature_impulse_shocks, rescale_response_values, rescale_response_values, get_resilience_measure, create_irf_report, set_ir_analysis_results
from scipy import stats, integrate
import pprint
from multiprocessing import Pool, freeze_support, RLock, cpu_count
from timeit import default_timer
from tqdm import tqdm
from time import time
import os
from datetime import datetime
from scipy.stats import gaussian_kde
from itertools import product
from impulseest import impulseest
from scipy.signal import detrend
from statsmodels.tsa.tsatools import detrend as detrend_statsmodels

from functools import partial
from sklearn.linear_model import LinearRegression


def visualize_network(routing_matrix):
    graph = nx.DiGraph()

    for i, row in enumerate(routing_matrix):
        for j, prob in enumerate(row):
            if prob > 0:
                graph.add_edge(i, j, weight=prob)

    pos = nx.spring_layout(graph)
    labels = {i: f'Node {i}' for i in range(len(routing_matrix))}
    nx.draw(graph, pos, with_labels=True, labels=labels, font_weight='bold', node_size=700, node_color='skyblue',
            font_color='black', font_size=8, edge_color='black',
            width=[d['weight'] * 5 for (u, v, d) in graph.edges(data=True)])
    plt.show()

    return None

def generate_linear_routing_matrix(num_nodes: int = None):

    matrix = [[0] * num_nodes for _ in range(num_nodes)]  # Create an n x n matrix filled with zeros
    for i in range(num_nodes-1):
        matrix[i][i+1] = 1
    return matrix


def generate_random_routing_matrix(num_nodes: int = None) -> np.ndarray:
    """
    Generates a routing matrix representing the probabilities of routing from one node to another.

    Args:
        num_nodes (int): The number of nodes in the network.

    Returns:
        np.ndarray: A routing matrix where each row represents the probabilities of routing from one node to other nodes.

    Raises:
        ValueError: If num_nodes is not a positive integer.

    """
    if not num_nodes:
        num_nodes = random.randint(5, 20)

    # Check if num_nodes is a positive integer
    if not isinstance(num_nodes, int) or num_nodes <= 0:
        raise ValueError("Number of nodes must be a positive integer.")

    # Initialize a routing matrix with zeros
    routing_matrix = np.zeros((num_nodes, num_nodes))

    # Iterate over nodes to populate routing matrix
    for i in range(num_nodes - 1):
        # Determine available destination nodes
        available_indices = [x for x in range(num_nodes) if x > i]
        # Limit the number of possible destinations to 3 or the remaining nodes
        max_number_of_destination_nodes = min(3, len(available_indices))

        # Decide the number of non-zero values for the current node
        if max_number_of_destination_nodes > 1:
            num_nonzero = np.random.randint(1, max_number_of_destination_nodes)
            #num_nonzero = int(np.random.triangular(1, (max_number_of_destination_nodes+1)/2, max_number_of_destination_nodes))
        else:
            num_nonzero = 1

        # Choose random destination nodes
        available_indices = available_indices[:num_nonzero]
        indices = np.random.choice(available_indices, size=num_nonzero, replace=False)

        # Generate random values for the chosen destination nodes
        values = np.random.rand(num_nonzero)
        # Normalize values so they sum up to 1
        values /= np.sum(values)
        # Assign the normalized values to the routing matrix
        routing_matrix[i, indices] = np.round(values, 2)

    return routing_matrix.tolist()



def define_routing_matrix(option: str = 'zahoransky'):


    if option == 'simple_model':
        routing_matrix = [
            [0.0, 0.8, 0.0, 0.0, 0.2, 0.0],
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

    elif option == 'middle_model':
        routing_matrix = [
             [0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
             [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

    elif option == 'zahoransky':

        routing_matrix = [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    elif option.split('_')[0] == 'linear':
        num_nodes = int(option.split('_')[1])
        routing_matrix = generate_linear_routing_matrix(num_nodes)

    elif option.split('_')[0] == 'random':
        num_nodes = int(option.split('_')[1])
        routing_matrix = generate_random_routing_matrix(num_nodes)
    else:
        routing_matrix = generate_random_routing_matrix()

    #visualize_network(routing_matrix)

    return routing_matrix


def plot_histogram(data: list):
    plt.hist(data, bins=48, density=False, edgecolor='black', alpha=0.7)

    # Adding labels and title
    plt.xlabel('Values')
    plt.ylabel('Frequency')
    plt.title('Histogram of Values')

    # Display the plot
    plt.show()


def simulate_network(network, sim_time, seed: int = 1):
    recs_all = []
    ciw.seed(random.randint(0, 999999))
    Q = ciw.Simulation(network, tracker=ciw.trackers.SystemPopulation())
    Q.simulate_until_max_time(sim_time)
    recs = Q.get_all_records()
    recs_all.extend(recs)
    system_state = pd.DataFrame(Q.statetracker.history, columns=['time', 'state'])
    return recs_all, system_state



def extract_event_logs(recs_all):
    all_event_logs_df = []
    for recs in recs_all:
        event_log_df = create_event_log(recs)
        all_event_logs_df.append(event_log_df)

    return all_event_logs_df


def create_event_log(event_records):
    event_log = []

    for record in event_records:
        log_entry = {
            "CustomerID": record.id_number,
            "CustomerClass": record.customer_class,
            "ArrivalTime": record.arrival_date,
            "WaitingTime": record.waiting_time,
            "ServiceStartTime": record.service_start_date,
            "ServiceTime": record.service_time,
            "ServiceEndTime": record.service_end_date,
            "TimeBlocked": record.time_blocked,
            "ExitTime": record.exit_date,
            "Destination": record.destination,
            "QueueSizeAtArrival": record.queue_size_at_arrival,
            "QueueSizeAtDeparture": record.queue_size_at_departure,
            "ServerID": record.server_id,
            "RecordType": record.record_type
        }

        event_log.append(log_entry)
    event_log_df = pd.DataFrame(event_log)
    event_log_df = event_log_df.sort_values(by=["CustomerID", "ExitTime"])

    return event_log_df


def extract_case_features(event_logs):
    event_logs_grouped = event_logs.groupby('CustomerID')
    # extract key data per customer id
    data_record = []
    for customer_id, group in event_logs_grouped:
        case_arrival_time = group.ArrivalTime.min()
        case_completion_time = group.ExitTime.max()
        lead_time = case_completion_time - case_arrival_time
        control_flow = [1] + group.Destination.tolist()[:-1] #remove last destination "-1" and add the first one (always "0")
        server_id_per_node = group.ServerID.tolist()
        data_record.append([customer_id, case_arrival_time, case_completion_time, lead_time, control_flow, server_id_per_node])

    date_records_df = pd.DataFrame(data_record, columns=['case_id', 'arrival', 'departure', 'lead_time', 'control_flow', 'server_id_per_node'])

    return date_records_df


def calc_timeframe(data, period):
    # Crete timeframe given max and min time from the log and a given period
    min_time = 0
    max_time = int(np.ceil(pd.concat([data['arrival'], data['departure']]).agg(['max'])))
    timeframe = range(min_time, max_time+period, period)
    return timeframe

def calc_arrivals_or_departures(data, column_name, timeframe):
    # Group the column values into intervals defined by 'timeframe'
    grouped = pd.cut(data[column_name], bins=timeframe)

    # Count the number of values in each interval
    grouped_counts = grouped.value_counts()

    # Sort the grouped counts by the bin intervals
    sorted_grouped_counts = grouped_counts.sort_index()

    # Reset the index and set it to start from 1
    sorted_grouped_counts.reset_index(drop=True, inplace=True)

    # Increment the index by 1 to start from 1 instead of 0
    sorted_grouped_counts.index += 1

    return sorted_grouped_counts


def calc_active_cases_at_window_end(case_arrivals, case_departures):
    cases_active = (case_arrivals - case_departures).cumsum()
    return cases_active


def calc_average_lead_time(data, column_name, timeframe):
    # Group the column values into intervals defined by 'timeframe'
    grouped = pd.cut(data[column_name], bins=timeframe)

    # Calculate the average value for each interval
    grouped_mean = data.groupby(grouped)['lead_time'].mean()

    # Reset the index and set it to start from 1
    grouped_mean.reset_index(drop=True, inplace=True)

    # Increment the index by 1 to start from 1 instead of 0
    grouped_mean.index += 1

    return grouped_mean


def calc_active_servers(data, timeframe):

    grouped = pd.cut(data['arrival'], bins=timeframe)
    data_grouped = data.groupby(grouped)
    # extract key data per customer id
    result = []
    for window, group in data_grouped:
        big_list = [(control_flow, server_id) for _, row in group.iterrows() for control_flow, server_id in
                    zip(row['control_flow'], row['server_id_per_node'])]
        active_servers = len(set(big_list))
        result.append([window, active_servers])

    index = range(1, len(data_grouped)+1)
    values = [value for _, value in result]

    active_servers = pd.Series(values, index=index, name='active_servers')

    # active_servers_df = pd.DataFrame(result, columns=['Interval', 'Value']).set_index('Interval')
    # active_servers_df.reset_index(drop=True, inplace=True)
    # active_servers_df.index += 1
    return active_servers


def add_current_activity_executed(event_log_df):
    event_logs_grouped = event_log_df.groupby('CustomerID')

    # extract key data per customer id
    data_record = []
    for customer_id, group in event_logs_grouped:
        group['calc_activity_executed'] = [1] + group['Destination'][:-1].values.tolist()
        data_record.append(group)

    # Concatenate the list of modified groups back into a single DataFrame
    event_log_df_ext = pd.concat(data_record)

    return event_log_df_ext


def calculate_average_utilization(event_log_df, timeframe):

    # Add column with the name of the currently executed activity for each event
    event_log_df_ext = add_current_activity_executed(event_log_df)

    # Define groupping based on the timeframe
    groupping = pd.cut(event_log_df_ext['ServiceEndTime'], bins=timeframe)
    # Sum up service time for each period and server/activity
    event_log_df_ext_grouped = event_log_df_ext.groupby([groupping, "calc_activity_executed"]).agg({'ServiceTime': 'sum'})
    # Define all values by the duration of the period to can utilization as a ration
    event_log_df_ext_grouped = event_log_df_ext_grouped / timeframe.step
    # Calculate average utilization for each period
    average_utilization = event_log_df_ext_grouped.groupby("ServiceEndTime").mean()*100

    average_utilization.index =  range(1, len(timeframe) )
    new_column_names = {'ServiceTime': 'active_servers'}
    event_log_df_ext_grouped = average_utilization.rename(columns=new_column_names)

    return average_utilization


def create_time_series(event_log_df, system_state, windowing: int = 10):

    # Extract relevant time info per case
    features_per_case = extract_case_features(event_log_df)

    # Crete timeframe given max and min time from the log and a given period
    timeframe = calc_timeframe(features_per_case, windowing)

    # Calculate time series for process features
    case_arrivals = calc_arrivals_or_departures(features_per_case, 'arrival', timeframe)
    case_lead_time = calc_average_lead_time(features_per_case, 'departure', timeframe)
    case_active = calc_active_cases(system_state, timeframe)
    #active_servers = calc_active_servers(features_per_case, timeframe)
    active_servers = calculate_average_utilization(event_log_df, timeframe)

    # Combine all time series to a dataframe
    time_series_df = pd.concat([case_arrivals, case_active, case_lead_time, active_servers], axis=1)
    time_series_df.columns = ['case_arrivals', 'case_active', 'case_lead_time', 'active_servers']

    return time_series_df


def extract_first_increasing_sequence(nums):
    if not nums:
        return []

    sequence = [nums[0]]
    for i in range(1, len(nums)):
        if nums[i] == sequence[-1] + 1:
            sequence.append(nums[i])
        elif nums[i] <= sequence[-1]:
            sequence = [nums[i]]
        else:
            break

    return sequence


def actual_response_normalization(ts_before_shock, ts_after_shock, forecast_horizon, resilience_scenario):
    before_shock = ts_before_shock[resilience_scenario['kpi']].values
    after_shock = ts_after_shock[resilience_scenario['kpi']].values
    option = resilience_scenario['detrending']

    if option == "past_avg":
        before_shock_mean = np.mean(before_shock)
        response_normalization = after_shock - before_shock_mean
    elif option.startswith('detrending_linear'):
        option_par = option.split('_')
        combined_data = np.concatenate((before_shock, after_shock))
        if len(option_par) == 4 and option_par[2] == 'past':
            past_data_length = int(option_par[3])
            combined_data = np.concatenate((before_shock[-past_data_length*forecast_horizon:], after_shock))
        elif len(option_par) == 3 and option_par[2] == 'future':
            combined_data = after_shock

        detrend_option = option_par[1]
        combined_data_detrend = detrend(combined_data, type=detrend_option)
        response_normalization = combined_data_detrend[-forecast_horizon:]

    elif option.startswith('detrending_linear_center'):
        past_data_length = int(option_par[3])
        combined_data = pd.concat([ts_before_shock.iloc[-past_data_length*forecast_horizon:], ts_after_shock])
        # Central data around the schock moment
        Y = combined_data[resilience_scenario['kpi']].values - after_shock[0]
        X = np.array(combined_data.index).reshape(-1,1) - resilience_scenario['disruption_moment']
        # fit linear regression without an intercept
        lm = LinearRegression(fit_intercept=False)
        lm.fit(X,Y)
        # predict linear trend
        preds = lm.predict(X)
        # remove linear trend from the central data
        response_normalization = Y[-forecast_horizon:] - preds[-forecast_horizon:]
    elif option.startswith('detrending_ma'):
        past_data_length = int(option.split('_')[3])
        window = int(max(np.ceil((past_data_length * forecast_horizon + forecast_horizon) * 0.2), 5))
        combined_data = np.concatenate((before_shock[-past_data_length * forecast_horizon:], after_shock))
        rolling_mean = pd.DataFrame(combined_data).rolling(window=window, center=True).mean()
        combined_data_detrend = combined_data - rolling_mean.T.values[0]
        response_normalization = combined_data_detrend[-forecast_horizon:]

    elif option.startswith('detrending_quadratic'):
        order = 2
        past_data_length = int(option.split('_')[3])
        combined_data = np.concatenate((before_shock[-past_data_length * forecast_horizon:], after_shock))
        combined_data_detrend = detrend_statsmodels(combined_data, order=2)
        response_normalization = combined_data_detrend[-forecast_horizon:]
    else:
        ValueError("Option is not correct. Select 'past_avg', 'detrending_linear', ...")

    return response_normalization

def define_tolerated_kpi_deviation(data_before_disruption, resilience_scenario):
    feature_std_before_shock = dict(zip(data_before_disruption.columns, data_before_disruption.std()))
    kpi_std = feature_std_before_shock[resilience_scenario['kpi']]
    tol_deviation = kpi_std * resilience_scenario['tol_level']
    return tol_deviation


def split_data_by_shock_moment(time_series, resilience_scenario):

    shock_index = resilience_scenario['disruption_moment']
    data_before_disruption = time_series.loc[:shock_index-1]
    data_after_disruption = time_series.loc[shock_index:]
    return data_before_disruption, data_after_disruption

def define_response_horizon(data_before_disruption, data_after_disruption, resilience_scenario):
    response_horizon = min(int(resilience_scenario['forecast_horizon'] * len(data_before_disruption)), len(data_after_disruption))
    return response_horizon


def calc_resilience_measures_actual_from_normalized_response(response_normalized, tol_deviation, resilience_scenario):

    deviation_periods_index = [i for i, v in enumerate(response_normalized) if v > tol_deviation]
    if deviation_periods_index:
        deviation_period_index_relevant = extract_first_increasing_sequence(deviation_periods_index)
        deviation_period_value_relevant = [response_normalized[i] for i in deviation_period_index_relevant]
        time_to_impact = deviation_period_index_relevant[0]
        recovery_moment = deviation_period_index_relevant[-1]
        recovery_time = len(deviation_period_index_relevant)
        max_impact_moment, max_impact = max(enumerate(deviation_period_value_relevant), key=lambda x: x[1])
        max_impact_moment = deviation_period_index_relevant[max_impact_moment]
        cum_loss = integrate.trapezoid(np.array(deviation_period_value_relevant)-tol_deviation)
    else:
        time_to_impact = 0
        recovery_moment = 0
        recovery_time = 0
        max_impact = 0
        max_impact_moment = 0
        cum_loss = 0

    result = {}
    result[IRAfields.tol_level.value] = resilience_scenario['tol_level']
    result[IRAfields.tol_deviation.value] = tol_deviation
    result[IRAfields.time_to_impact.value] = time_to_impact
    result[IRAfields.time_to_recovery.value] = recovery_moment
    result[IRAfields.recovery_time.value] = recovery_time
    result[IRAfields.max_impact.value] = max_impact
    result[IRAfields.max_impact_moment.value] = max_impact_moment
    result[IRAfields.cum_loss.value] = cum_loss
    result_df = pd.DataFrame(result, index=[resilience_scenario['disruption_type']])

    return result_df


def calc_resilience_measures_actual(event_log_df, system_state, resilience_scenario):

    # CREATE TIME SERIES THAT RECORD SYSTEM-LEVEL PROCESS BEHAVIOR
    time_series = create_time_series(event_log_df, system_state, resilience_scenario['windowing'])
    time_series = time_series_clean_up(time_series, option='interpolation_linear')

    # ESTIMATE DISRUPTION MAGNITUDE
    #resilience_scenario = set_disruption_magnitude(time_series, resilience_scenario)
    resilience_scenario = set_disruption_magnitude_new(time_series, resilience_scenario)


    # Split data based on the shock moment
    ts_before_shock, ts_after_shock = split_data_by_shock_moment(time_series, resilience_scenario)

    # Define response_horizon and update data length after the shock:
    response_horizon = define_response_horizon(ts_before_shock, ts_after_shock, resilience_scenario)
    resilience_scenario['forecast_horizon_int'] = response_horizon

    ts_after_shock = ts_after_shock[:response_horizon]

    # Define tolerated response deviation
    tol_deviation = define_tolerated_kpi_deviation(ts_before_shock, resilience_scenario)
    resilience_scenario['tol_deviation'] = tol_deviation

    # Normalize response
    # options = ['past_avg',
    #            'detrending_linear_past_2',
    #            'detrending_linear_future',
    #            'detrending_linear_center_2',
    #            'detrending_quadratic_past_2',
    #            'detrending_ma_past_2_w_10']
    #
    # for option in options:
    #     resilience_scenario['detrending'] = option
    #     response_normalized = actual_response_normalization(ts_before_shock, ts_after_shock, response_horizon, resilience_scenario)  #'past_avg', 'detrending_linear_past_3'
    #     plot_actual_response(ts_after_shock, response_normalized, tol_deviation, resilience_scenario, f"Simulated response: {option}")



    response_normalized = actual_response_normalization(ts_before_shock, ts_after_shock, response_horizon, resilience_scenario)  #'past_avg', 'detrending_linear_past_3'
    # plot actual response
    plot_actual_response(ts_after_shock, response_normalized, tol_deviation, resilience_scenario, "Simulated response")

    # main calculations: detect resilience measures given response curve
    result_df = calc_resilience_measures_actual_from_normalized_response(response_normalized, tol_deviation, resilience_scenario)

    result_df['impulse_feature'] = resilience_scenario['disruption_type']
    result_df['estimate_type'] = 'as_is'

    return result_df, resilience_scenario


def plot_time_series(time_series, resilience_scenario):

    norm_arrivals = resilience_scenario['arrivals']['rates'][0]
    pick_arrival = resilience_scenario['arrivals']['rates'][1]
    windowing = resilience_scenario['windowing']
    shock_moment = resilience_scenario['disruption_moment']

    fig, axes = plt.subplots(nrows=len(time_series.columns), ncols=1, figsize=(10, 8))

    # Plot each column in a separate subplot
    for i, column in enumerate(time_series.columns):
        time_series[column].plot(ax=axes[i])
        axes[i].set_ylabel(column)
        if shock_moment is not None:
            axes[i].axvline(x=shock_moment, color='r', linestyle='--')
    plt.title(f"Arrival rate: {norm_arrivals}, pick arrival: {pick_arrival}, windowing {windowing}")

    plt.tight_layout()
    plt.show()
    plt.close()


def calc_active_cases(system_state, timeframe):

    # Group the column values into intervals defined by 'timeframe'
    grouped = pd.cut(system_state['time'], bins=timeframe)

    # Find the maximum value in each interval
    grouped_max = system_state.groupby(grouped).max()

    # Reset the index and set it to start from 1
    grouped_max.reset_index(drop=True, inplace=True)
    grouped_max.index += 1

    return grouped_max['state']



def create_network(resilience_scenario):

    # Define model (using a routing matrix)
    routing_matrix = resilience_scenario['routing_matrix']
    #if resilience_scenario['plot']:
    #    visualize_network(routing_matrix)

    num_nodes = len(routing_matrix)

    # Disruption in the arrivals
    Pi = ciw.dists.PoissonIntervals(
        rates=resilience_scenario['arrivals']['rates'],
        endpoints=resilience_scenario['arrivals']['endpoints'],
        max_sample_date=resilience_scenario['arrivals']['max_sample_date']
    )
    dist_arrival = [Pi] + [None] * (num_nodes - 1)

    # Define disruption in the available resources through service rate
    #dist_service_rate = [resilience_scenario['service_rate']] * num_nodes
    dist_service_rate = resilience_scenario['service_rate']

    # Define disruption in the available resources through number of servers per node
    server_schedule_all = [resilience_scenario['server_schedule'] for _ in range(num_nodes)]

    network = ciw.create_network(
        arrival_distributions=dist_arrival,
        service_distributions=dist_service_rate,
        routing=routing_matrix,
        number_of_servers=server_schedule_all
    )

    return network


class TimeDependentServiceRate(ciw.dists.Distribution):
    def sample(self, t, ind=None):
        if 1500.0 < t <= 1520.0:
            return ciw.dists.Exponential(rate=0.5).sample()
        return ciw.dists.Exponential(rate=2.0).sample()


def define_max_duration_for_triangular_dist(option):


    if option == 'simple':
        max_duration = 8 # 2 1->2
    elif option == 'middle':
        max_duration = 10 # 4 2->3
    elif option == 'complex':
        max_duration = 12 # 6 3->6
    else:
        raise ValueError("Invalid max duration for the triangular dist. Choose 'simple', 'middle', or 'complex'.")

    return max_duration

def define_service_rates(routing_matrix, complexity: str = 'zahoransky'):
    num_nodes = len(routing_matrix)

    if complexity.split('_')[0] == 'deterministic':
        duration = int(complexity.split('_')[1])
        service_rates = [ciw.dists.Deterministic(value=duration)] * num_nodes

    elif complexity.split('_')[0] == 'triangular':
        triangular_shaping = [0, 1, 2]
        max_duration = define_max_duration_for_triangular_dist(complexity)
        parameters = [item * max_duration for item in triangular_shaping]
        service_rates = [ciw.dists.Triangular(lower=parameters[0], mode=parameters[1], upper=parameters[2])] * num_nodes

    elif complexity.split('_')[0] == 'normal':
        mu = float(complexity.split('_')[1])
        sigma = float(complexity.split('_')[2])
        service_rates = [ciw.dists.Normal(mean=mu, sd=sigma)] * num_nodes

    elif complexity.split('_')[0] == 'lognormal':
        mu = float(complexity.split('_')[1])
        sigma = float(complexity.split('_')[2])
        service_rates = [ciw.dists.Normal(mean=mu, sd=sigma)] * num_nodes

    elif complexity == 'zahoransky':
        service_rates = [
            ciw.dists.Lognormal(mean=0.2, sd=0.4),
            ciw.dists.Normal(mean=0.5, sd=0.1),
            ciw.dists.Normal(mean=0.6, sd=0.15),
            ciw.dists.Gamma(shape=0.9, scale=0.7),
            ciw.dists.Gamma(shape=0.8, scale=0.8),
            ciw.dists.Lognormal(mean=0.4, sd=0.4),
            ciw.dists.Lognormal(mean=0.4, sd=0.4),
            ciw.dists.Lognormal(mean=0.1, sd=0.5),
            ciw.dists.Gamma(shape=1.0, scale=0.5),
            ciw.dists.Lognormal(mean=0.25, sd=0.5),
            ciw.dists.Lognormal(mean=0.07, sd=0.3),
            ciw.dists.Normal(mean=0.8, sd=0.3),
            ciw.dists.Lognormal(mean=1.3, sd=0.4),
            ciw.dists.Normal(mean=1.0, sd=0.4),
            ciw.dists.Normal(mean=0.8, sd=0.3)]
    else:
        raise ValueError("Invalid service rates. Choose 'simple', 'middle', 'complex, or 'zahoransky'.")

    return service_rates


def set_resilience_scenario(disruption_type: str = 'no_disruption',
                            process_model: str = 'zahoransky',
                            process_complexity: str = 'zahoransky',
                            windowing: int = 40,
                            pick_arrival_rate: float = 0.6,
                            normal_arrival_rate: float = 0.3,
                            tol_level: float = 0.1,
                            detrending: str = 'detrending_linear_past_3',
                            forecast_horizon: float = 0.1):

    # define general simulation paramters
    ciw_sim_shock_start = 7000
    ciw_sim_end = 10000

    resilience_scenario = {'process_model': process_model,
                           'routing_matrix': None,
                           'process_complexity': process_complexity,
                           'service_rate': None,
                           'arrivals': {'rates': list,  # or 0.4
                                        'endpoints': list,
                                        'max_sample_date': int},
                           'server_schedule': 1,
                           'windowing': windowing,
                           'tol_level': tol_level,
                           'disruption_size_std': None,
                           'disruption_size': None,
                           'forecast_horizon': forecast_horizon,
                           'kpi': "case_lead_time",
                           'plot': False,
                           'detrending': detrending
                           }

    resilience_scenario['routing_matrix'] = define_routing_matrix(resilience_scenario['process_model'])
    resilience_scenario['service_rate'] = define_service_rates(resilience_scenario['routing_matrix'], process_complexity)
    #visualize_network(resilience_scenario['routing_matrix'])

    if disruption_type == 'disruption_in_arrivals':
        resilience_scenario['disruption_type'] = 'case_arrivals'
        resilience_scenario['arrivals'] = {'rates': [normal_arrival_rate, pick_arrival_rate, normal_arrival_rate],  # or 0.4
                                            'endpoints': [ciw_sim_shock_start, ciw_sim_shock_start+resilience_scenario['windowing'], ciw_sim_end],
                                            'max_sample_date': ciw_sim_end}

    elif disruption_type == 'case_active':
        resilience_scenario['disruption_type'] = disruption_type
        resilience_scenario['arrivals'] = {'rates': [normal_arrival_rate, pick_arrival_rate, normal_arrival_rate],  # or 0.4
                                            'endpoints': [ciw_sim_shock_start, ciw_sim_shock_start+resilience_scenario['windowing'], ciw_sim_end],
                                            'max_sample_date': ciw_sim_end}

    else:
        ValueError("Invalid disruption scenario. Choose 'disruption_in_arrivals' or 'no_disruption'")

    shock_index = int(resilience_scenario['arrivals']['endpoints'][0] // resilience_scenario['windowing'] + 1)
    resilience_scenario['disruption_moment'] = shock_index

    return resilience_scenario



def estimate_tobe_and_asis_disruption(time_series, feature, resilience_scenario, rate):
    # Define the shock moment
    shock_index = resilience_scenario['disruption_moment']


    # Define data before and after the disruption
    data_before_disruption = time_series.loc[:shock_index-1]
    data_after_disruption = time_series.loc[shock_index:]

    feature_mean = data_before_disruption[feature].mean()
    feature_std = data_before_disruption[feature].std()
    disruption_2_std = feature_mean + 2 * feature_std
    disruption_3_std = feature_mean + 3 * feature_std
    disruption_actual = data_after_disruption[feature].max()
    deviation_2_std = round(abs(disruption_actual-disruption_2_std) / disruption_actual *100, 4)
    deviation_3_std = round(abs(disruption_actual-disruption_3_std) / disruption_actual *100, 4)

    result = {}
    result['rate'] = rate
    result['feature'] = feature
    result['disruption_actual'] = disruption_actual
    result['disruption_2_std'] = disruption_2_std
    result['disruption_3_std'] = disruption_3_std
    result['deviation_2_std'] = deviation_2_std
    result['deviation_3_std'] = deviation_3_std
    result_df = pd.DataFrame(result, index=[0])

    return result_df


def generate_feature_combinations(feature_names: list, must_features: list = [], only_base=True):
    target_order = ['case_arrivals', 'active_servers', 'case_active', 'case_lead_time']

    combinations = []
    if only_base:
        base_combination = [value for value in feature_names]
        combinations = [base_combination]
        # TODO: make sure that additional features are not considered???
    else:
        kpi_values = 'case_lead_time'
        f_disr_values = [item for item in feature_names if item != kpi_values]
        f_add_values = []
        for number_of_disr_f in range(1, len(f_disr_values)+1):
            for f_disr_combination in itertools.combinations(f_disr_values, number_of_disr_f):
                for number_of_add_f in range(0, len(f_add_values)+1):
                    for f_add_combination in itertools.combinations(f_add_values, number_of_add_f):
                        combination = [kpi_values]
                        combination.extend(list(f_disr_combination))
                        combination.extend(list(f_add_combination))
                        if all(element in combination for element in must_features):
                            combination_reordered = [col for col in target_order if col in combination]
                            combinations.append(combination_reordered)

    return combinations



def warm_up_and_cool_down_detection(data, q_level):

    # warm-up detection based on active cases
    cut_value = np.quantile(data, q_level)
    in_scope_windows = [idx for idx, val in enumerate(data['case_active']) if val > cut_value]
    if in_scope_windows:
        warm_up_cut_window = in_scope_windows[0]
        # cool-down detection based on active cases
        cool_down_cut_window = in_scope_windows[-1]

        result = data[warm_up_cut_window:cool_down_cut_window]
    else:
        result = data
    return result



def model_diagnostics(model_fitted, trend, percentile, model_id, window_length):
    output = {}
    # General info
    # TODO: make sure we use all relevant information from the model_fitted object
    #output[Diagnostics.log_name.value] = log_object.log_name
    #output[Diagnostics.features_init_n.value] = len(log_object.metric_name_initial)
    #output[Diagnostics.features_init_name.value] = str(log_object.metric_name_initial)
    #output[Diagnostics.features_calc.value] = len(log_object.metric_name_calc)
    #output[Diagnostics.features_calc_name.value] = str(log_object.metric_name_calc)
    #output[Diagnostics.scenario.value] = str(log_object.resilience_scenario)
    output[Diagnostics.model_id.value] = model_id
    #output[Diagnostics.f_disruption.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.f_disruptions.value]))
    #output[Diagnostics.f_additional.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.f_additionals.value]))
    #output[Diagnostics.f_performance.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.kpi.value]))
    output[Diagnostics.features_model.value] = len(model_fitted.names)
    output[Diagnostics.features_model_name.value] = ', '.join(str(x) for x in model_fitted.names)
    #output[Diagnostics.kpi.value] = str(list(log_object.resilience_scenario[ResilienceScenarioSets.kpi.value]))
    #output[Diagnostics.kpi.value] = log_object.kpi
    # Model setting info
    output[Diagnostics.observations.value] = model_fitted.nobs
    output[Diagnostics.window.value] = window_length
    output[Diagnostics.wucd.value] = percentile
    output[Diagnostics.trend.value] = trend
    output[Diagnostics.model_order.value] = model_fitted.k_ar
    output[Diagnostics.aic.value] = model_fitted.aic
    output[Diagnostics.aic.value] = model_fitted.bic
    output[Diagnostics.hqic.value] = model_fitted.hqic
    output[Diagnostics.fpe.value] = model_fitted.fpe

    if model_fitted.k_ar > 0:
        # Adequacy test
        kpi_fit = model_fitted.fittedvalues
        res = model_fitted.resid
        kpi_v = kpi_fit + res
        n = model_fitted.nobs
        k = model_fitted.df_model
        output[Diagnostics.R2.value] = round(r2_score(kpi_v, kpi_fit)*100, 2)
        #output[Diagnostics.R2_adj.value] = round(1 - ((1 - r2_score(kpi_v, kpi_fit)) * (n - 1) / (n - k - 1)), 4) * 100
        output[Diagnostics.is_stable.value] = model_fitted.is_stable()
        test_whiteness = model_fitted.test_whiteness(model_fitted.k_ar + 1)
        output[Diagnostics.is_white_noise.value] = test_whiteness.conclusion_str.split(': ')[-1]
    else:
        output[Diagnostics.R2.value] = 0
        #output[Diagnostics.R2_adj.value] = 0
        output[Diagnostics.is_stable.value] = 'na'
        output[Diagnostics.is_white_noise.value] = 'na'

    output[Diagnostics.model_accepted.value] = 'na'
    output_df = pd.DataFrame(output, [0])

    return output_df



def get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario):

    result_expected = pd.DataFrame()
    kpi = resilience_scenario[ResilienceScenarioSets.kpi.value]
    kpi_index = opt_irf.model.names.index(kpi)

    for feature_index, feature in enumerate(opt_irf.model.names):
        if feature != kpi:
            temp = pd.DataFrame()
            for horizon_h, response_values in enumerate(opt_irf.irfs):
                response_values_selected = response_values[kpi_index][feature_index]
                selected_value_df = pd.DataFrame(response_values_selected, index=[feature], columns=[horizon_h])
                temp = pd.concat([temp, selected_value_df], axis=1)
            result_expected = pd.concat([result_expected, temp], axis=0)

    # get standard errors
    result_stderr = pd.DataFrame()
    for feature_index, feature in enumerate(opt_irf.model.names):
        if feature != kpi:
            temp = pd.DataFrame()
            for horizon_h, response_values in enumerate(opt_irf.stderr()):
                response_values_selected = response_values[kpi_index][feature_index]
                selected_value_df = pd.DataFrame(response_values_selected, index=[feature], columns=[horizon_h])
                temp = pd.concat([temp, selected_value_df], axis=1)
            result_stderr = pd.concat([result_stderr, temp], axis=0)


    return result_expected, result_stderr


def get_tolerated_kpi_deviation(feature_impulse_shocks, resilience_scenario):
    kpi = resilience_scenario[ResilienceScenarioSets.kpi.value]
    tol_deviation = resilience_scenario['tol_level'] * feature_impulse_shocks[kpi]
    return tol_deviation


def define_rescaling_factor(data_before_disruption, resilience_scenario):
    feature_impulse_shocks = dict(zip(data_before_disruption.columns, data_before_disruption.std()))
    feature_impulse_shocks = {key: value * resilience_scenario['disruption_size_std'] for key, value in
                              feature_impulse_shocks.items()}
    return feature_impulse_shocks


def plot_var_irf(irf_values_scaled, irf_values_scaled_upper, irf_values_scaled_lower, resilience_scenario):
    if resilience_scenario['plot']:
        plt.plot(irf_values_scaled.T.values, linestyle='-', label='Expected')
        plt.plot(irf_values_scaled_upper.T.values, linestyle='--', label='Upper')
        plt.plot(irf_values_scaled_lower.T.values, linestyle='--', label='Lower')
        plt.axhline(y=resilience_scenario['tol_deviation'], color='r', linestyle=':')
        plt.title("Rescaled VAR IRF")
        plt.grid()
        plt.show()
        plt.close()

def resilience_analysis_standard(resilience_scenario,
                                 all_diagnostics,
                                 all_models):

    opt_model = get_opt_model(all_diagnostics, all_models)
    data_before_disruption = get_opt_model_data_before(all_diagnostics, all_models)
    data_after_disruption = get_opt_model_data_after(all_diagnostics, all_models)

    response_horizon = define_response_horizon(data_before_disruption, data_after_disruption, resilience_scenario)
    resilience_scenario['forecast_horizon_int'] = response_horizon

    opt_irf, ir_analysis_successful = get_irf_analysis(opt_model, resilience_scenario['forecast_horizon_int'])

    if ir_analysis_successful:

        if resilience_scenario['plot']:
            opt_irf.plot(impulse=resilience_scenario['disruption_type'], response=resilience_scenario['kpi'])
            plt.title("Orignal VAR IRF")
            plt.show()

        irf_values, irf_stderr = get_kpi_response_to_impulse_in_disruption_features(opt_irf, resilience_scenario)
        disruption_magnitude_factor = define_rescaling_factor(data_before_disruption, resilience_scenario)
        irf_values_scaled = rescale_response_values(irf_values, disruption_magnitude_factor)
        irf_stderr_scaled = rescale_response_values(irf_stderr, disruption_magnitude_factor)


        # get expected resilience measures
        resilience_measures = get_resilience_measure(irf_values_scaled, resilience_scenario['tol_deviation'], resilience_scenario)

        # Extend report with upper values
        q = stats.norm.ppf(1 - 0.01 / 2)
        irf_values_scaled_upper = irf_values_scaled + q * irf_stderr_scaled
        resilience_measures_upper = get_resilience_measure(irf_values_scaled_upper, resilience_scenario['tol_deviation'], resilience_scenario)
        scope_columns = ['time_to_impact',
                         'time_to_recover',
                         'recovery_time',
                         'maximum_impact',
                         'max_impact_moment',
                         'cum_loss']
        resilience_measures_upper = resilience_measures_upper[scope_columns]
        resilience_measures_upper.columns = ['upper_' + col for col in resilience_measures_upper.columns]
        resilience_measures = pd.merge(resilience_measures, resilience_measures_upper, left_index=True, right_index=True, how='left')

        # Extend report with lower values
        irf_values_scaled_lower = irf_values_scaled - q * irf_stderr_scaled
        resilience_measures_lower = get_resilience_measure(irf_values_scaled_lower, resilience_scenario['tol_deviation'], resilience_scenario)
        resilience_measures_lower = resilience_measures_lower[scope_columns]
        resilience_measures_lower.columns = ['lower_' + col for col in resilience_measures_lower.columns]
        resilience_measures = pd.merge(resilience_measures, resilience_measures_lower, left_index=True, right_index=True, how='left')

        plot_var_irf(irf_values_scaled, irf_values_scaled_upper, irf_values_scaled_lower, resilience_scenario)

        report = create_irf_report(resilience_measures, all_diagnostics, resilience_measures['tol_level'])
        # swap upper and lower end values for the time_to_impact
        report['upper_time_to_impact'], report['lower_time_to_impact'] = report['lower_time_to_impact'], report['upper_time_to_impact']
        # If expected bound for time_to_impact is 0 and lower bound > 0, we replace the 0 value with lower bound value + 1:
        if report['time_to_impact'].values[0] == 0.0 and report['lower_time_to_impact'].values[0] > report['time_to_impact'].values[0]:
           report['time_to_impact'] = report['lower_time_to_impact'] + 1
        # If upper bound for time_to_impact is not detected, we replace the 0 value with expected value + 1:
        if report['upper_time_to_impact'].values[0] == 0.0 and report['upper_time_to_impact'].values[0] < report['time_to_impact'].values[0]:
           report['upper_time_to_impact'] = report['time_to_impact'] + 1

    else:
        resilience_measures = get_resilience_measure(None, 'failed', resilience_scenario)
        report = create_irf_report(resilience_measures, all_diagnostics, tol_level)

    return report


def fit_VAR_models(event_log_df, system_state, resilience_scenario):

    # Define the shock moment
    shock_index = resilience_scenario['disruption_moment']

    # Apply our approach to find optimal VAR model
    window_sizes = [30, 40, 50, 60, 70, 80]

    percentiles = [0.0, 0.01, 0.05, 0.1, 0.15, 0.2]
    trends = ['n', 'c', 'ct']
    only_base_feature = False
    feature_names = ['case_arrivals', 'case_active', 'case_lead_time']
    all_diagnostics = pd.DataFrame()
    all_models = []
    model_id = 1

    all_feature_combinations = generate_feature_combinations(feature_names, must_features=[resilience_scenario['disruption_type']], only_base=only_base_feature)

    for window_length in window_sizes:

        # CREATE TIME SERIES THAT RECORD SYSTEM-LEVEL PROCESS BEHAVIOR
        time_series = create_time_series(event_log_df, system_state, window_length)
        time_series = time_series_clean_up(time_series, option='interpolation_linear')

        resilience_scenario = set_disruption_magnitude_new(time_series, resilience_scenario)
        # Define data before and after the disruption
        data_before_disruption = time_series.loc[:shock_index - 1]
        data_after_disruption = time_series.loc[shock_index:]

        resilience_scenario['tol_deviation'] = define_tolerated_kpi_deviation(data_before_disruption, resilience_scenario)


        for percentile in percentiles:
            data = warm_up_and_cool_down_detection(data_before_disruption, percentile)
            for feature_combinations in all_feature_combinations:
                data_selected = data[feature_combinations]
                for trend in trends:
                    try:
                        model_fitted = VAR(data_selected).fit(ic='aic', verbose=False, trend=trend)
                        model_id += 1
                        all_models.append([model_id, model_fitted, data_before_disruption, data_after_disruption])
                        diagnostics = model_diagnostics(model_fitted, trend, percentile, model_id, window_length)
                        all_diagnostics = pd.concat([all_diagnostics, diagnostics], ignore_index=True)
                    except:
                        continue

    return all_models, all_diagnostics


def save_dict_to_text(dictionary, folder_name):
    with open(f"{folder_name}/resilience_scenario.txt", 'w') as file:
        for key, value in dictionary.items():
            file.write(f"{key}: {value}\n")


def plot_actual_response(ts_after_shock, response_normalized, tol_deviation, resilience_scenario, title):
    if resilience_scenario['plot']:
        fig, ax1 = plt.subplots()
        plt.plot(ts_after_shock[resilience_scenario['kpi']].values, label="Actual response")
        plt.plot(response_normalized, label="Normalized response")
        plt.axhline(y=tol_deviation, label="Tolerated deviation", color='r', linestyle='--')
        ax1.set_xlabel("Samples", fontsize=11)
        ax1.set_ylabel("Impulse response value", fontsize=11)
        plt.grid()
        plt.title(title)
        plt.show()
        plt.close()

    return None


def plot_non_parametric_ir(ir_est, tol_deviation, resilience_scenario, title):
    if resilience_scenario['plot']:
        fig, ax1 = plt.subplots()
        lns2 = ax1.plot(ir_est, label="Regularized estimated IR", linestyle='dashed', linewidth=1.5, color='C1')
        plt.axhline(y=tol_deviation, label="Tolerated deviation", color='r', linestyle='--')
        ax1.set_xlabel("Samples", fontsize=11)
        ax1.set_ylabel("Impulse response value", fontsize=11)

        lns = lns2
        labs = [l.get_label() for l in lns]
        ax1.legend(lns, labs, loc='lower right')
        ax1.grid()
        plt.title(title)
        plt.show()

def calc_resilience_measures_estimated_nonpar(time_series, resilience_scenario):
    feature = resilience_scenario['disruption_type']
    input = time_series[feature].values
    output = time_series[resilience_scenario['kpi']].values
    ir_est = impulseest(input, output, n=len(input)-1, RegularizationKernel='DC')

    # Split data based on the shock moment
    # ts_before_shock, ts_after_shock = split_data_by_shock_moment(time_series, resilience_scenario)
    # # Define response_horizon and update data length after the shock:
    # response_horizon = define_response_horizon(ts_before_shock, ts_after_shock, resilience_scenario)
    # ts_after_shock = ts_after_shock[:response_horizon]
    # # Define tolerated response deviation
    # feature_std_before_shock = dict(zip(ts_before_shock.columns, ts_before_shock.std()))
    # kpi_std = feature_std_before_shock[resilience_scenario['kpi']]
    # tol_deviation = kpi_std * resilience_scenario['tol_level']
    tol_deviation = resilience_scenario['tol_deviation']
    response_horizon = resilience_scenario['forecast_horizon_int']

    # plotting and saving impulse responses
    plot_non_parametric_ir(ir_est, tol_deviation, resilience_scenario, "Non-parametric estimation (original)")
    # rescale IR by std of disruption feature times the size of disruption in std
    ir_est_scaled = ir_est * resilience_scenario['disruption_size_std'] * time_series[feature].std()
    # consider only values within the response horizon
    ir_est_list = np.transpose(ir_est_scaled).tolist()[0][:response_horizon]
    # plotting and saving impulse responses
    plot_non_parametric_ir(ir_est_list, tol_deviation, resilience_scenario, "Non-parametric estimation (rescaled)")


    deviation_periods = [i for i, v in enumerate(ir_est_list) if v > tol_deviation]
    if deviation_periods:
        time_to_impact = deviation_periods[0]
        recovery_moment = deviation_periods[-1]
        recovery_time = len(deviation_periods)
        # max_impact_moment, max_impact = max(enumerate(response_values.values), key=lambda x: abs(x[1]))
        max_impact_moment, max_impact = max(enumerate(ir_est_list), key=lambda x: x[1])

        cum_loss = integrate.trapezoid((np.array(ir_est_list[time_to_impact:recovery_moment]) - tol_deviation))
    else:
        time_to_impact = 0
        recovery_moment = 0
        recovery_time = 0
        max_impact = 0
        max_impact_moment = 0
        cum_loss = 0

    result_df = set_ir_analysis_results(tol_deviation, feature, resilience_scenario, time_to_impact, recovery_moment,
                                        recovery_time, max_impact, max_impact_moment, cum_loss)

    result_df['estimate_type'] = 'nonpar'
    result_df = result_df.drop('response_feature', axis=1)
    return result_df


def calc_resilience_measures_estimated(event_log_df, system_state, resilience_scenario):

    all_models, all_diagnostics = fit_VAR_models(event_log_df, system_state, resilience_scenario)

    all_diagnostics, adequate_model_found = model_adequacy_check(all_diagnostics)

    # Use obtained optimal model for IRAnalysis
    irf_results = pd.DataFrame()
    if adequate_model_found:
        # Optimal model selection based on the AIC
        all_diagnostics = optimal_model_selection(all_diagnostics)
        window_length = all_diagnostics[all_diagnostics['optimal'] == 'yes']['window'].values[0]
        # Default Impulse-Response Analysis
        irf_results = resilience_analysis_standard(resilience_scenario, all_diagnostics, all_models)

    return irf_results, window_length


def set_disruption_magnitude_new(time_series, resilience_scenario):
    # Define the shock moment
    shock_index = resilience_scenario['disruption_moment']
    disruption_feature = resilience_scenario['disruption_type']

    # Define data before and after the disruption
    data_before_disruption = time_series.loc[:shock_index - 1]
    max_deviation_value = time_series.loc[shock_index][disruption_feature]

    avg_before_disruption = data_before_disruption[disruption_feature].mean()
    std_before_disruption = data_before_disruption[disruption_feature].std()
    deviation = max(max_deviation_value - avg_before_disruption, 0)
    resilience_scenario['disruption_size'] = round(deviation, 1)
    deviation_in_std = deviation / std_before_disruption
    resilience_scenario['disruption_size_std'] = round(deviation_in_std, 1)

    if resilience_scenario['plot']:
        print(f"disruption magnitude: {resilience_scenario['disruption_size_std']}")
    return resilience_scenario

def set_disruption_magnitude(time_series, resilience_scenario):

    # Define the shock moment
    shock_index = resilience_scenario['disruption_moment']
    disruption_feature = resilience_scenario['disruption_type']

    # Define data before and after the disruption
    data_before_disruption = time_series.loc[:shock_index-1]
    data_after_disruption = time_series.loc[shock_index:]

    horizon_cut = define_response_horizon(data_before_disruption, data_after_disruption, resilience_scenario)
    data_after_disruption = data_after_disruption[:horizon_cut]

    avg_before_disruption = data_before_disruption[disruption_feature].mean()
    std_before_disruption = data_before_disruption[disruption_feature].std()

    deviation_periods_index = [i for i, v in enumerate(data_after_disruption[disruption_feature].values) if v > avg_before_disruption]
    deviation_period_index_relevant = extract_first_increasing_sequence(deviation_periods_index)
    deviation_periods_value_relevant = [v for i, v in enumerate(data_after_disruption[disruption_feature].values) if i in deviation_period_index_relevant]
    if deviation_periods_value_relevant:
        _, max_deviation_value = max(enumerate(deviation_periods_value_relevant), key=lambda x: abs(x[1]))
        deviation_in_std = (max_deviation_value - avg_before_disruption) / std_before_disruption
        deviation = (max_deviation_value - avg_before_disruption)
        resilience_scenario['disruption_size_std'] = round(deviation_in_std,1)
        resilience_scenario['disruption_size'] = round(deviation,1)

    return resilience_scenario


def process_resilience_data(resilience_measures_actual, resilience_measures_estimated, resilience_scenario):


    # Assign values directly to dictionary keys
    #resilience_measures_actual.update({'impulse_feature': 'case_arrivals_actual', 'estimate_type': 'as_is'})

    # Filter DataFrame based on condition
    resilience_measures_estimated_impulse = resilience_measures_estimated[resilience_measures_estimated['impulse_feature'] == resilience_scenario['disruption_type']]

    # Define common column lists
    common_columns = ['impulse_feature', 'tol_level', 'tol_deviation']
    column_rel_upper = common_columns + ['upper_time_to_impact', 'upper_time_to_recover', 'upper_recovery_time', 'upper_maximum_impact', 'upper_max_impact_moment', 'upper_cum_loss']
    column_rel_exp = common_columns + ['time_to_impact', 'time_to_recover', 'recovery_time', 'maximum_impact', 'max_impact_moment', 'cum_loss']
    column_rel_lower = common_columns + ['lower_time_to_impact', 'lower_time_to_recover', 'lower_recovery_time', 'lower_maximum_impact', 'lower_max_impact_moment', 'lower_cum_loss']

    a = resilience_measures_estimated_impulse[column_rel_upper]
    b = resilience_measures_estimated_impulse[column_rel_exp]
    c = resilience_measures_estimated_impulse[column_rel_lower]
    a = a.rename(columns=dict(zip(a.columns, b.columns)))
    b = b.rename(columns=dict(zip(b.columns, b.columns)))
    c = c.rename(columns=dict(zip(c.columns, b.columns)))
    a['estimate_type'] = 'upper'
    b['estimate_type'] = 'expected'
    c['estimate_type'] = 'lower'

    # Concatenate DataFrames
    resilience_measures_combined = pd.concat([resilience_measures_actual, a, b, c], axis=0, keys=column_rel_exp)

    # Reset index
    resilience_measures_combined.reset_index(drop=True, inplace=True)
    # round values
    columns_to_round = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    resilience_measures_combined[columns_to_round] = resilience_measures_combined[columns_to_round].round(decimals=1)

    # add simulation attributes
    resilience_measures_combined['disruption_size_std'] = round(resilience_scenario['disruption_size_std'], 1)
    resilience_measures_combined['detrending'] = resilience_scenario['detrending']
    resilience_measures_combined['tol_level'] = resilience_scenario['tol_level']
    resilience_measures_combined['forecast_horizon'] = resilience_scenario['forecast_horizon']
    resilience_measures_combined['disruption_type'] = resilience_scenario['disruption_type']
    resilience_measures_combined['picked_arrival_rate'] = resilience_scenario['arrivals']['rates'][1]
    resilience_measures_combined['normal_arrival_rate'] = resilience_scenario['arrivals']['rates'][0]
    resilience_measures_combined['windowing'] = resilience_scenario['windowing']
    resilience_measures_combined['process_model'] = resilience_scenario['process_model']
    resilience_measures_combined['process_complexity'] = resilience_scenario['process_complexity']

    if resilience_scenario['plot']:
        focus = ['estimate_type', 'time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
        print(resilience_measures_combined.loc[:,focus])

    return resilience_measures_combined


def plot_estimations_as_hist_agg(all_results, folder_name, plot: bool=False, save: bool=True):

    plot_cols = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']

    all_results['est_category'] = all_results['estimate_type'].apply(lambda x: 'actually' if x == 'as_is' else 'estimated')

    grouped_list = all_results.groupby('est_category').agg({
        'time_to_impact': list,
        'recovery_time': list,
        'maximum_impact': list,
        'cum_loss': list
    })
    for col in plot_cols:
        plt.figure(figsize=(8, 6))
        for estimate_type, data in grouped_list.iterrows():
            plt.hist(data[col], alpha=0.5, label=estimate_type)
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.title(f'Histogram of Average {col} by Estimate Type')
        plt.legend()
        if plot:
            plt.show()
        if save:
            plt.savefig(f"{folder_name}/experiment_{col}_histogram.png")
        plt.close()  # Close the figure to release memory

    return None


def plot_estimations_as_hist(all_results, folder_name, plot: bool=False, save: bool=True):

    plot_cols = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']

    grouped_list = all_results.groupby('estimate_type').agg({
        'time_to_impact': list,
        'recovery_time': list,
        'maximum_impact': list,
        'cum_loss': list
    })

    for col in plot_cols:
        plt.figure(figsize=(8, 6))
        for estimate_type, data in grouped_list.iterrows():
            if estimate_type in ['as_is', 'upper', 'lower']:
                plt.hist(data[col], bins=40, alpha=0.5, label=estimate_type)
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.title(f'Histogram of Average {col} by Estimate Type')
        plt.legend()
        if plot:
            plt.show()
        if save:
            plt.savefig(f"{folder_name}/experiment_{col}_histogram.png")  # Save the figure
        plt.close()  # Close the figure to release memory

    return None

def results_aggregation_avg_std(all_results, folder_name, agg_focus: str = 'mean'):

    # print average values
    averages_df = all_results.groupby('estimate_type').agg({
        'time_to_impact': agg_focus,
        'recovery_time': agg_focus,
        'maximum_impact': agg_focus,
        'cum_loss': agg_focus
    })

    custom_order = ['as_is', 'upper', 'expected', 'lower']
    averages_df = averages_df.loc[custom_order]

    averages_df.to_csv(f"{folder_name}/results_aggregated_{agg_focus}.csv")
    print(f"Aggregated {agg_focus} values")
    print(averages_df)

    # print standard deviations
    std_df = all_results.groupby('estimate_type').agg({
        'time_to_impact': 'std',
        'recovery_time': 'std',
        'maximum_impact': 'std',
        'cum_loss': 'std'
    })
    std_df = std_df.loc[custom_order]
    print("Standard Deviation")
    print(std_df)
    std_df.to_csv(f"{folder_name}/results_aggregated_std.csv")

    return averages_df


def time_series_clean_up(time_series, option: str = 'drop'):
    has_missing_values = time_series.isna().any(axis=1)

    if has_missing_values.any():
        na_counts = time_series.isna().sum().sum()

        if option == 'interpolation_linear':
            time_series = time_series.interpolate(method="linear")
        else:
            time_series = time_series.dropna()
        print(f"Time series has {na_counts} missing values. Solution: {option} missing values")

    return time_series


def run_experiment(resilience_scenario):
    max_runs = 5
    run = 0
    while run < max_runs:
        result = experiment(resilience_scenario)
        run += 1
        if result is not None:
            result = extend_results_with_scenario_info(result, resilience_scenario)
            return result

    return result

def experiment(resilience_scenario):

    # DEFINE PROCESS NETWORK
    network = create_network(resilience_scenario)
    # SIMULATE PROCESS
    recs_all, system_state = simulate_network(network, resilience_scenario['arrivals']['max_sample_date'])
    # EXTRACT EVENT LOG FROM SIMULATED BEHAVIOR
    event_log_df = create_event_log(recs_all)

    # PRINT TIME SERIES
    #if resilience_scenario['plot']:
    #    plot_time_series(time_series, resilience_scenario)

    # CALCULATE ESTIMATED RESILIENCE MEASURES
    resilience_measures_estimated, window_length = calc_resilience_measures_estimated(event_log_df, system_state, resilience_scenario)
    resilience_scenario = update_window_size_in_resilience_scenario(resilience_scenario, window_length)

    # CALCULATE ACTUAL RESILIENCE MEASURES
    resilience_measures_actual, resilience_scenario = calc_resilience_measures_actual(event_log_df, system_state, resilience_scenario)

    if not resilience_measures_estimated.empty:
        combined_resilience_results = process_resilience_data(resilience_measures_actual, resilience_measures_estimated, resilience_scenario)
        return combined_resilience_results
    else:
        return None


def calc_CI_hits(results, option: str = 'CI_hits', groupby: str = 'experiment_id'):

    output = {
        'time_to_impact': [],
        'recovery_time': [],
        'maximum_impact': [],
        'cum_loss': []
    }

    grouped_results = results.groupby(groupby)
    for group_id, grouped_data in grouped_results:
        for measure in output.keys():
            # Extract upper, lower, and as_is values for the current column
            upper_value = grouped_data.loc[(results['estimate_type'] == 'upper'), measure].values[0]
            lower_value = grouped_data.loc[(results['estimate_type'] == 'lower'), measure].values[0]
            as_is_value = grouped_data.loc[(results['estimate_type'] == 'as_is'), measure].values[0]
            # Check if as_is value falls within the upper and lower bounds
            if option == 'CI_hits':
                is_within_range = 1 if lower_value <= as_is_value <= upper_value else 0
            elif option == 'CI_hits_u':
                is_within_range = 1 if as_is_value <= upper_value else 0
            elif option == 'CI_hits_l':
                is_within_range = 1 if as_is_value >= lower_value else 0
            elif option == 'CI_hits_u_nonpar':
                non_par = grouped_data.loc[(results['estimate_type'] == 'nonpar'), measure].values[0]
                is_within_range = 1 if as_is_value <= non_par else 0
            elif option == 'CI_hits_l_nonpar':
                non_par = grouped_data.loc[(results['estimate_type'] == 'nonpar'), measure].values[0]
                is_within_range = 1 if as_is_value >= non_par else 0
            else:
                ValueError(f"Wrong option {option}. Use CI_hits, CI_hits_u, or CI_hits_l")
            output[measure].append(is_within_range)

    output_df = pd.DataFrame(output)
    output_df_report = round(output_df.sum() / len(output_df), 4)
    output_df_report['sample_size'] = len(output_df)
    output_df = pd.DataFrame(output_df_report).T
    output_df.index = [option]

    return output_df


def calculate_confidence_interval(data, confidence_level=0.95):
    """
    Calculate the confidence interval for a sample data array.

    Parameters:
        data (array-like): The sample data.
        confidence_level (float, optional): The desired confidence level (default is 0.95).

    Returns:
        tuple: A tuple containing the lower and upper bounds of the confidence interval.
    """
    mean = np.mean(data)
    std_error = stats.sem(data)
    margin_of_error = std_error * stats.t.ppf((1 + confidence_level) / 2, len(data) - 1)
    confidence_interval = (mean - margin_of_error, mean + margin_of_error)
    return confidence_interval


def calculate_relative_overlap(interval_actual, interval_est):
    start_act, end_act = interval_actual
    start_est, end_est = interval_est

    overlap_start = max(start_act, start_est)
    overlap_end = min(end_act, end_est)

    overlap_length = max(0, overlap_end - overlap_start)
    actual_length = end_act - start_act

    if actual_length == 0:
        return 0

    return round((overlap_length / actual_length) * 100, 2)


def dist_coverage_by_interval(data, interval):
    # Convert data to numpy array
    data = np.array(data)

    # Create a kernel density estimation (KDE) from the data
    try:
        kde = gaussian_kde(data)

        # Calculate the cumulative distribution function (CDF) of the KDE
        cdf = lambda x: kde.integrate_box_1d(-np.inf, x)

        # Unpack the interval tuple
        interval_start, interval_end = interval

        # Calculate the probability of the interval using the CDF
        prob_interval = cdf(interval_end) - cdf(interval_start)
        result = round(prob_interval * 100, 2)
    except:
        result = 0

    return result



def get_hist_and_CI(results, remove_outliers: list = [False, 'iqr', 1.5]):
    measures = ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']
    measure_types = ['lower', 'expected', 'upper', 'as_is']

    # Initialize the output dictionary
    output_hist = {measure: {measure_type: [] for measure_type in measure_types} for measure in measures}

    # Group datata and extract values
    grouped_results = results.groupby('experiment_id')
    for group_id, grouped_data in grouped_results:
        for measure in output_hist.keys():
            for type in measure_types:
                value = grouped_data.loc[(results['estimate_type'] == type), measure].values[0]
                output_hist[measure][type].append(value)

    # Caclculate confidence interval
    output_CI = {measure: {measure_type: [] for measure_type in measure_types} for measure in measures}
    for measure in output_CI.keys():
        for type in measure_types:
            if type == "as_is" and remove_outliers[0]:
                output_hist_filtered = remove_outliers_from_data(output_hist[measure][type], remove_outliers[1], remove_outliers[2])
                output_hist[measure][type] = output_hist_filtered
                CI = calculate_confidence_interval(output_hist_filtered, confidence_level=0.95)
            else:
                CI = calculate_confidence_interval(output_hist[measure][type], confidence_level=0.95)
            output_CI[measure][type] = CI

    return output_hist, output_CI

def calc_CI_overlap(output_CI):
    output_CI_overlap = {key: [] for key in output_CI.keys()}
    for measure in output_CI_overlap.keys():
        est_master_CI = (output_CI[measure]['lower'][0], output_CI[measure]['upper'][1])
        act_master_CI = output_CI[measure]['as_is']
        output_CI_overlap[measure] = calculate_relative_overlap(act_master_CI, est_master_CI)

    # Save master CI overlap results
    output_CI_overlap_df = pd.DataFrame(output_CI_overlap, index=['IntervalOverlap'] )

    return output_CI_overlap_df


def calc_CI_dist_coverage(output_hist, output_CI):
    output_CI_dist_coverage = {key: [] for key in output_hist.keys()}

    for measure in output_hist.keys():
        est_master_CI = (output_CI[measure]['lower'][0], output_CI[measure]['upper'][1])
        ratio = dist_coverage_by_interval(output_hist[measure]['as_is'], est_master_CI)
        output_CI_dist_coverage[measure] = ratio
    output_CI_dist_coverage_df = pd.DataFrame(output_CI_dist_coverage, index=['DistCover'] )

    return output_CI_dist_coverage_df


def boxplot_with_master_CI(output_hist, output_CI, folder_name, plot: bool=False, save: bool=True):
    measures = [['time_to_impact', 'recovery_time'], ['maximum_impact', 'cum_loss']]

    for i, measure_group in enumerate(measures):
        fig, axs = plt.subplots(1, len(measure_group), figsize=(12, 6), sharey=True)
        for j, measure in enumerate(measure_group):
            data = output_hist[measure]['as_is']
            CI = (output_CI[measure]['lower'][0], output_CI[measure]['upper'][1])
            ax = axs[j]
            ax.boxplot(data)
            ax.plot([1, 1], CI, marker='_', markersize=16, color='red')  # Plot CI as a line
            ax.set_title(f"{measure}")
        # Set common labels
        fig.text(0.01, 0.5, 'Values', va='center', rotation='vertical')
        fig.suptitle('Boxplots and master CI')
        plt.tight_layout()
        if plot:
            plt.show()
        if save:
            plt.savefig(f"{folder_name}/boxplot_master_CI_{i}.png")  # Save the figure
        plt.close()

    return None


def histogram_with_master_CI(output_hist, output_CI, folder_name, plot: bool=False, save: bool=True):
    measures = [['time_to_impact', 'recovery_time'], ['maximum_impact', 'cum_loss']]

    for i, measure_group in enumerate(measures):
        fig, axs = plt.subplots(1, len(measure_group), figsize=(12, 6), sharey=True)
        for j, measure in enumerate(measure_group):
            data = output_hist[measure]['as_is']
            CI_lower = output_CI[measure]['lower'][0]
            CI_upper = output_CI[measure]['upper'][1]
            ax = axs[j]
            ax.hist(data, bins=30, color='skyblue', edgecolor='black')  # Plot histogram
            ax.axvline(x=CI_lower, color='red', linestyle='--')  # Plot lower CI line
            ax.axvline(x=CI_upper, color='red', linestyle='--')  # Plot upper CI line
            ax.set_title(f"{measure}")
        # Set common labels
        fig.text(0.00, 0.5, 'Friquency', va='center', rotation='vertical')
        fig.suptitle('Histograms with master CI lines')
        plt.tight_layout()
        if plot:
            plt.show()
        if save:
            plt.savefig(f"{folder_name}/histogram_master_CI_{i}.png")  # Save the figure
        plt.close()

    return None

def histogram_with_minor_CI(output_hist, output_CI, folder_name, plot: bool = False, save: bool = True):

    # Plot histograms for each main key
    color_coding = {'lower': 'red', 'expected': 'green', 'upper': 'black'}

    for main_key, sub_data in output_CI.items():
        plt.figure()
        plt.hist(sub_data['as_is'], bins=30, alpha=0.7, label='as_is', color='blue')

        # Plot vertical lines for other subkeys
        for subkey, values in sub_data.items():
            if subkey == 'as_is':
                plt.hist(output_hist[main_key][subkey], bins=30, density=True, alpha=0.5, color='blue', edgecolor='black')
            else:
                plt.axvline(x=values[0], linestyle='--', color=color_coding[subkey], label=subkey + '_lower')
                plt.axvline(x=values[1], linestyle='--', color=color_coding[subkey], label=subkey + '_upper')

        plt.xlabel('Value')
        plt.ylabel('Frequency')
        plt.title(f'Histogram for as-is {main_key} vs. all bounds')
        plt.legend()
        if plot:
            plt.show()
        if save:
            plt.savefig(f"{folder_name}/histogram_CI_{main_key}.png")  # Save the figure
        plt.close()

    return None


def remove_outliers_from_data(data, method='iqr', factor=1.5):
    """
    Remove outliers from a list of numbers using different techniques.

    Parameters:
    - data (list): The data sample containing numeric values.
    - method (str): The method used to identify and remove outliers.
                    Options are 'iqr' (Interquartile Range), 'std' (Standard Deviation),
                    or 'mad' (Median Absolute Deviation).
                    Default is 'iqr'.
    - factor (float): The multiplier to adjust the threshold for outlier detection.
                      Used with 'iqr' method for adjusting the IQR range,
                      with 'std' method for adjusting the standard deviation threshold,
                      and with 'mad' method for adjusting the MAD threshold.
                      Default is 1.5.

    Returns:
    - list: The data sample with outliers removed.
    """
    if method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - factor * iqr
        upper_bound = q3 + factor * iqr
        #return [x for x in data if x >= lower_bound and x <= upper_bound]
        return [x for x in data if x <= upper_bound]

    elif method == 'std':
        mean = np.mean(data)
        std_dev = np.std(data)
        lower_bound = mean - factor * std_dev
        upper_bound = mean + factor * std_dev
        #return [x for x in data if x >= lower_bound and x <= upper_bound]
        return [x for x in data if x <= upper_bound]

    elif method == 'mad':
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        lower_bound = median - factor * mad
        upper_bound = median + factor * mad
        # return [x for x in data if x >= lower_bound and x <= upper_bound]
        return [x for x in data if x <= upper_bound]

    else:
        raise ValueError("Invalid method. Choose 'iqr', 'std', or 'mad'.")


def calc_MAPE(all_results):

    measure_types = ['upper', 'expected', 'lower']

    df = pd.DataFrame()
    averages_df = all_results.groupby('estimate_type').agg({
        'time_to_impact': list,
        'recovery_time': list,
        'maximum_impact': list,
        'cum_loss': list
    })
    from sklearn.metrics import mean_absolute_percentage_error

    result = []
    for resilience_measure in ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']:
        for measure_type in measure_types:
            actual = np.array(averages_df.loc['as_is', resilience_measure])
            forecast = np.array(averages_df.loc[measure_type, resilience_measure])
            sum_actual = sum(actual)
            weighted_mape = round(sum(np.abs(forecast - actual)) / sum(actual) * 100 , 2)
            result.append([resilience_measure, 'wMAPE_' + measure_type, weighted_mape])

    # Convert the list of lists into a DataFrame
    df = pd.DataFrame(result, columns=['Metric', 'Category', 'Value'])

    # Transpose the DataFrame
    df = df.pivot(index='Category', columns='Metric', values='Value')
    df = df.loc[:,['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']]
    return df



def calc_agg_point_deviation(all_results):
    agg_focus = ['mean', 'median']
    measure_types =  ['upper', 'nonpar']# ['upper', 'expected', 'lower']

    df = pd.DataFrame()
    for focus in agg_focus:
        averages_df = all_results.groupby('estimate_type').agg({
            'time_to_impact': focus,
            'recovery_time': focus,
            'maximum_impact': focus,
            'cum_loss': focus
        })
        for measure_type in measure_types:
            if measure_type in averages_df.index:
                deviation = round( abs(averages_df.loc['as_is'] - averages_df.loc[measure_type]) / averages_df.loc['as_is'] * 100, 2)
                deviation = deviation.rename(f'{focus}_{measure_type}')
                df = pd.concat([df, deviation], axis=1)

    return df.T

def resutls_aggregation(results, folder_name=None, remove_outliers=False, groupby: str = 'experiment_id'):

    # MEASURE: count how many times CI covers the actual values
    output_CI_hits_df = calc_CI_hits(results, option='CI_hits', groupby=groupby)
    output_CI_hits_df_u = calc_CI_hits(results, option='CI_hits_u', groupby=groupby)
    output_CI_hits_df_l = calc_CI_hits(results, option='CI_hits_l', groupby=groupby)
    #output_CI_hits_df_u_nonpar = calc_CI_hits(results, option='CI_hits_u_nonpar', groupby=groupby)
    #output_CI_hits_df_l_nonpar = calc_CI_hits(results, option='CI_hits_l_nonpar', groupby=groupby)

    # MEASURE: Calculate point deviation
    #output_agg_point_deviation = calc_agg_point_deviation(results)

    # MEASURE: Calculate point deviation
    #output_agg_MAPE = calc_MAPE(results)

    # MEASURE: Get master CI overlap ration for each measure
    #output_agg_CI_overlap_df = calc_CI_overlap(output_CI)

    # MEASURE: CI coverage of the distribution
    #output_agg_CI_dist_coverage_df = calc_CI_dist_coverage(output_hist, output_CI)

    combined_df = pd.concat([output_CI_hits_df,
                             output_CI_hits_df_u,
                             output_CI_hits_df_l,
                             #output_CI_hits_df_u_nonpar,
                             #output_CI_hits_df_l_nonpar,
                             #output_agg_point_deviation
                             #output_agg_MAPE
                             ], ignore_index=False)
    combined_df['filtering'] = remove_outliers
    return combined_df


def main(n_runs: int = 20):
    # option 1
    # resilience_scenario = set_resilience_scenario(disruption_type='disruption_in_arrivals', # case_active, disruption_in_arrivals
    #                                               process_model='zahoransky', #linear_1
    #                                               process_complexity='zahoransky', #deterministic_2
    #                                               windowing=70,
    #                                               pick_arrival_rate=1.5,
    #                                               normal_arrival_rate=0.45,
    #                                               tol_level = 0.3,
    #                                               detrending = 'detrending_ma_past_2', #detrending_linear_past_3
    #                                               forecast_horizon = 0.05)
    # option 2
    # resilience_scenario = set_resilience_scenario(disruption_type='disruption_in_arrivals', # case_active, disruption_in_arrivals
    #                                               process_model='zahoransky', #linear_1
    #                                               process_complexity='zahoransky', #deterministic_2
    #                                               windowing=70,
    #                                               pick_arrival_rate=1.3,
    #                                               normal_arrival_rate=0.45,
    #                                               tol_level = 0.1,
    #                                               detrending = 'detrending_linear_past_2', #detrending_linear_past_3
    #                                               forecast_horizon = 0.1)

    # option 3
    resilience_scenario = set_resilience_scenario(disruption_type='disruption_in_arrivals', # case_active, disruption_in_arrivals
                                                  process_model='zahoransky', #linear_1
                                                  process_complexity='zahoransky', #deterministic_2
                                                  windowing=70,
                                                  pick_arrival_rate=1.5,
                                                  normal_arrival_rate=0.45,
                                                  tol_level = 0.3,
                                                  detrending = 'detrending_linear_past_2', #detrending_linear_past_3
                                                  forecast_horizon = 0.1)


    all_results = pd.DataFrame()

    # RUN SEVERAL EXPERIMENTS
    for exp_id in range(1, n_runs+1):
        print(f"Experiment: {exp_id}")
        # DEFINE RESILIENCE SCENARIO
        results = run_experiment(resilience_scenario)
        if results is not None:
            results['experiment_id'] = len(all_results) / len(results) + 1
            all_results = pd.concat([all_results, results], ignore_index=True)

    folder_name = create_output_folder()
    all_results.to_csv(f"{folder_name}/results.csv")
    # CALCULATE AGGREGATED RESILIENCE MEASURES
    all_results_agg = resutls_aggregation(all_results)
    all_results_agg.to_csv(f"{folder_name}/results_aggregated_testing.csv", index=True)
    if resilience_scenario['plot']:
        print(all_results_agg.loc[:, ['time_to_impact', 'recovery_time', 'maximum_impact', 'cum_loss']])

    save_dict_to_text(resilience_scenario, folder_name)
    plot_estimations_as_hist(all_results, folder_name, plot=True, save=True)
    #plot_estimations_as_hist_agg(all_results, folder_name, plot=True, save=False)

def update_simulation_scenario(resilience_scenario, specific_sim_setting):
    arrival_rate, windowing, model_type, model_complexity = specific_sim_setting
    if arrival_rate:
        resilience_scenario['arrivals']['rates'][1] = arrival_rate

    if windowing:
        resilience_scenario['windowing'] = windowing
        resilience_scenario['arrivals']['endpoints'][1] = resilience_scenario['arrivals']['endpoints'][0] + windowing
        shock_index = resilience_scenario['arrivals']['endpoints'][0] // resilience_scenario['windowing'] + 1
        resilience_scenario['disruption_moment'] = shock_index



    return resilience_scenario


def set_simulation_sensitivity_parameters(n_runs: int = 100):
    model_option_list = [1]
    model_options = ['linear_' + str(item) for item in model_option_list]
    model_complexity_list = [2]
    model_complexities = ['deterministic_' + str(item) for item in model_complexity_list]

    detrending_options = [
        #'past_avg',
        'detrending_linear_past_2',
        #'detrending_linear_future',
        #'detrending_linear_center_2',
        #'detrending_quadratic_past_2',
        #'detrending_ma_past_2',

    ]

    # simulation_parameters for Zahoransky experiment
    simulation_parameters = {
        'picked_arrival_rate': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8],
        #'picked_arrival_rate': [1.5],
        'normal_arrival_rate':  [0.45],
        'windowing': [70],
        'process_model': ['zahoransky'],
        'process_complexity': ['zahoransky'],
        'detrending': detrending_options,
        'tol_level': [0.3],
        'forecast_horizon': [0.1]
    }

    simulation_parameter_combinations = list(product(
        simulation_parameters['picked_arrival_rate'],
        simulation_parameters['normal_arrival_rate'],
        simulation_parameters['windowing'],
        simulation_parameters['process_model'],
        simulation_parameters['process_complexity'],
        simulation_parameters['detrending'],
        simulation_parameters['tol_level'],
        simulation_parameters['forecast_horizon'],
    ))

    all_arguments = []
    for i, specific_sim_setting in enumerate(simulation_parameter_combinations):

        picked_arrival_rate, normal_arrival_rate, windowing, process_model, process_complexity, detrending, tol_level, forecast_horizon = specific_sim_setting
        resilience_scenario = set_resilience_scenario(disruption_type='disruption_in_arrivals',
                                                      process_model=process_model,
                                                      process_complexity=process_complexity,
                                                      windowing=windowing,
                                                      pick_arrival_rate=picked_arrival_rate,
                                                      normal_arrival_rate=normal_arrival_rate,
                                                      detrending=detrending,
                                                      tol_level=tol_level,
                                                      forecast_horizon=forecast_horizon
                                                      )

        arguments = [resilience_scenario] * n_runs
        all_arguments.extend(arguments)

    return all_arguments, list(simulation_parameters.keys())


def create_output_folder():
    # Create the folder
    folder_name = f"output/simulations/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(folder_name, exist_ok=True)
    print(f"Experiment folder '{folder_name}' created successfully.")

    return folder_name


def run_sensitivity_results_aggregation(all_results, groupby, sensitivity_par = None):

    if sensitivity_par is not None:
        sensitivity_par = ['picked_arrival_rate',
                           'normal_arrival_rate',
                           'windowing',
                           'process_model',
                           'process_complexity',
                           'detrending',
                           'tol_level',
                           'forecast_horizon']

    folder_name = create_output_folder()
    all_results.to_csv(f"{folder_name}/results.csv")
    all_results_grouped = all_results.groupby(sensitivity_par)
    all_output = pd.DataFrame()
    for group_name, data in all_results_grouped:
        if groupby == 'experiment_id':
            picked_arrival_rate, normal_arrival_rate, windowing, process_model, process_complexity, detrending, tol_level, forecast_horizon = group_name
        elif groupby == 'disruption_size_std':
            picked_arrival_rate, normal_arrival_rate, windowing, process_model, process_complexity, detrending, tol_level, forecast_horizon, disruption_std = group_name


        output = resutls_aggregation(data, groupby=groupby)
        output.reset_index(inplace=True)
        output['picked_arrival_rate'] = picked_arrival_rate
        output['normal_arrival_rate'] = normal_arrival_rate
        output['windowing'] = windowing
        output['process_model'] = process_model
        output['process_complexity'] = process_complexity
        output['detrending'] = detrending
        output['tol_level'] = tol_level
        output['forecast_horizon'] = forecast_horizon
        if groupby == 'disruption_size_std':
            output['disruption_size_std'] = size_std

        all_output = pd.concat([all_output, output])

    all_output.to_csv(f"{folder_name}/results_aggregated_{groupby}.csv", index=True)

    return None

def run_sensitivity_simulation(num_cores=None, n_runs=100):

    all_results = pd.DataFrame()

    arguments, sensitivity_par = set_simulation_sensitivity_parameters(n_runs)

    # Multiprocessing setup
    if num_cores is None:
        num_cores = cpu_count() - 2

    freeze_support()  # for Windows support
    tqdm.set_lock(RLock())  # for managing output contention

    with Pool(num_cores, initializer=tqdm.set_lock, initargs=(tqdm.get_lock(),)) as p:
        for results in tqdm(p.imap(run_experiment, arguments), desc="Running Experiments", total=len(arguments)):
            if results is not None:
                results['experiment_id'] = len(all_results) / len(results) + 1
                all_results = pd.concat([all_results, results], ignore_index=True)

    groupby_options = ['experiment_id', 'disruption_size_std']
    for groupby in groupby_options:
        #run_sensitivity_results_aggregation(all_results, groupby, sensitivity_par)
        run_multiprocessing_results_evaluation(all_results, sensitivity_par=sensitivity_par, num_cores=num_cores)

def extend_results_with_scenario_info(results, resilience_scenario):
    results['disruption_type'] = resilience_scenario['disruption_type']
    results['picked_arrival_rate'] = resilience_scenario['arrivals']['rates'][1]
    results['normal_arrival_rate'] = resilience_scenario['arrivals']['rates'][0]
    results['windowing'] = resilience_scenario['windowing']
    results['process_model'] = resilience_scenario['process_model']
    results['process_complexity'] = resilience_scenario['process_complexity']
    results['detrending'] = resilience_scenario['detrending']
    results['tol_level'] = resilience_scenario['tol_level']
    results['forecast_horizon'] = resilience_scenario['forecast_horizon']
    results['disruption_size_std'] = resilience_scenario['disruption_size_std']

    return results


def multi_processing(resilience_scenario, num_cores=None, n_runs=100):

    # Multiprocessing setup
    if num_cores is None:
        num_cores = cpu_count() - 2

    all_results = pd.DataFrame()
    arguments = [resilience_scenario] * n_runs

    freeze_support()  # for Windows support
    tqdm.set_lock(RLock())  # for managing output contention

    with Pool(num_cores, initializer=tqdm.set_lock, initargs=(tqdm.get_lock(),)) as p:
        for results in tqdm(p.imap(run_experiment, arguments), desc="Running Experiments", total=len(arguments)):
            if results is not None:
                results['experiment_id'] = len(all_results) / len(results) + 1
                results['disruption_type'] = resilience_scenario['disruption_type']
                results['picked_arrival_rate'] = resilience_scenario['arrivals']['rates'][1]
                results['normal_arrival_rate'] = resilience_scenario['arrivals']['rates'][0]
                results['windowing'] = resilience_scenario['windowing']
                results['process_model'] = resilience_scenario['process_model']
                results['process_complexity'] = resilience_scenario['process_complexity']
                results['detrending'] = resilience_scenario['process_complexity']
                results['tol_level'] = resilience_scenario['process_complexity']
                results['forecust_horizon'] = resilience_scenario['process_complexity']
                results['disruption_size_std'] = resilience_scenario['disruption_size_std']
                all_results = pd.concat([all_results, results], ignore_index=True)

    return all_results

def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours} hours, {minutes} minutes, and {seconds} seconds"


def run_multiprocessing_results_evaluation(all_results, sensitivity_par=None, num_cores=None):
    folder_name = create_output_folder()
    all_results.to_csv(f"{folder_name}/results.csv")

    if sensitivity_par is None:
        sensitivity_par = ['picked_arrival_rate',
                   'normal_arrival_rate',
                   'windowing',
                   'process_model',
                   'process_complexity',
                   'detrending',
                   'tol_level',
                   'forecast_horizon']

    focuses = ['experiment_id', 'disruption_size_std']

    for focus in focuses:
        if focus == 'disruption_size_std':
            sensitivity_par_adj = sensitivity_par + [focus]
        else:
            sensitivity_par_adj = sensitivity_par
        process_groups(all_results, sensitivity_par_adj, focus, folder_name, num_cores)

    return None

def process_group(group_name, data, focus):

    if focus == 'disruption_size_std':
        picked_arrival_rate, normal_arrival_rate, windowing, process_model, process_complexity, detrending, tol_level, forecast_horizon, size_std = group_name
    else:
        picked_arrival_rate, normal_arrival_rate, windowing, process_model, process_complexity, detrending, tol_level, forecast_horizon = group_name

    output = resutls_aggregation(data)
    output.reset_index(inplace=True)
    output['picked_arrival_rate'] = picked_arrival_rate
    output['normal_arrival_rate'] = normal_arrival_rate
    output['windowing'] = windowing
    output['process_model'] = process_model
    output['process_complexity'] = process_complexity
    output['detrending'] = detrending
    output['tol_level'] = tol_level
    output['forecast_horizon'] = forecast_horizon
    if focus == 'disruption_size_std':
        output['disruption_size_std'] = size_std

    print(f"Group completed: {group_name}")
    return output


def process_group_wrapper(args, focus):
    return process_group(*args, focus)


def process_groups(data, columns, focus, output_folder, num_cores=None):

    all_results_grouped = data.groupby(columns)
    all_output = pd.DataFrame()

    total_groups = len(all_results_grouped)
    progress_bar = tqdm(total=total_groups, desc='Processing groups')

    if num_cores is None:
        num_cores = cpu_count()-2

    with Pool(num_cores) as pool:
        func_partial = partial(process_group_wrapper, focus=focus)
        results = pool.map(func_partial, all_results_grouped)

    for output in results:
        all_output = pd.concat([all_output, output])

    output_filename = os.path.join(output_folder, f"results_aggregated_{focus}.csv")
    all_output.to_csv(output_filename, index=True)
    return output_filename


def update_window_size_in_resilience_scenario(resilience_scenario, new_window_size):
    resilience_scenario['windowing'] = new_window_size
    resilience_scenario['arrivals']['endpoints'][1] = resilience_scenario['arrivals']['endpoints'][0] + resilience_scenario['windowing']
    shock_index = int(resilience_scenario['arrivals']['endpoints'][0] // resilience_scenario['windowing'] + 1)
    resilience_scenario['disruption_moment'] = shock_index

    return resilience_scenario



if __name__ == "__main__":
    start_time = time()
    #folder_name = os.path.join(os.getcwd(), 'output', 'simulations', '20240510_181047_1000_runs')
    #all_results = pd.read_csv(os.path.join(folder_name, 'results.csv'))
    #plot_estimations_as_hist(all_results, folder_name, plot=True, save=True)
    #run_multiprocessing_results_evaluation(folder_name, num_cores=1)

    #main(n_runs=1)

    run_sensitivity_simulation(num_cores=50, n_runs=1000)
    end_time = time()
    elapsed_time = end_time - start_time
    formatted_time = format_time(elapsed_time)
    print(f"Execution took {formatted_time}")