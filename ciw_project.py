import ciw
import matplotlib.pyplot as plt
import random
import networkx as nx
import numpy as np
import pandas as pd
from packages.axillary_classes import IRAfields


def create_random_process_routing_matrix(num_nodes):
    upper_triangular_matrix = np.triu(np.random.rand(num_nodes, num_nodes), k=1)

    routing_matrix = (upper_triangular_matrix.T / upper_triangular_matrix.sum(axis=1)).T

    # Display the result
    print("Generated Routing Matrix:")
    print(routing_matrix)

    return routing_matrix


def create_branching_routing_matrix(num_tasks, transition_prob, branching_prob):
    routing_matrix = np.zeros((num_tasks, num_tasks))

    for i in range(num_tasks - 1):
        routing_matrix[i][i + 1] = transition_prob

        # Introduce branching with a certain probability
        if random.random() < branching_prob:
            next_task = random.randint(i + 2, num_tasks - 1)
            routing_matrix[i][next_task] = transition_prob

    # Normalize probabilities to sum to 1
    for i in range(num_tasks):
        total_prob = sum(routing_matrix[i])
        if total_prob > 0:
            routing_matrix[i] = [prob / total_prob for prob in routing_matrix[i]]

    return routing_matrix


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






def generate_random_routing_matrix(num_nodes: int) -> np.ndarray:
    """
    Generates a routing matrix representing the probabilities of routing from one node to another.

    Args:
        num_nodes (int): The number of nodes in the network.

    Returns:
        np.ndarray: A routing matrix where each row represents the probabilities of routing from one node to other nodes.

    Raises:
        ValueError: If num_nodes is not a positive integer.

    """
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


def generate_routing_matrix_version_0():

    routing_matrix = [
        [0.0, 0.8, 0.0, 0.0, 0.2, 0.0],
        [0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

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
    ciw.seed(seed)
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


def create_time_series(event_log_df, system_state, windowing: int = 10):

    # Extract relevant time info per case
    features_per_case = extract_case_features(event_log_df)

    # Crete timeframe given max and min time from the log and a given period
    timeframe = calc_timeframe(features_per_case, windowing)

    # Calculate time series for process features
    case_arrivals = calc_arrivals_or_departures(features_per_case, 'arrival', timeframe)
    case_departures = calc_arrivals_or_departures(features_per_case, 'departure', timeframe)
    #case_active_at_window_end = calc_active_cases_at_window_end(case_arrivals, case_departures)
    case_lead_time = calc_average_lead_time(features_per_case, 'departure', timeframe)
    case_active = calc_active_cases(system_state, timeframe)
    active_servers = calc_active_servers(features_per_case, timeframe)



    # Combine all time series to a dataframe
    time_series_df = pd.concat([case_arrivals, case_active, case_departures, case_lead_time, active_servers], axis=1)
    time_series_df.columns = ['case_arrivals', 'case_active', 'case_departures', 'case_lead_time', 'active_servers']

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


def calculate_resilience_measures(time_series, resilience_scenario):

    # Define the shock moment
    tol_level = resilience_scenario['tol_level']
    shock_index = resilience_scenario['arrivals']['endpoints'][0] // resilience_scenario['windowing']

    # Define data before and after the disruption
    data_before_disruption = time_series.loc[:shock_index]
    data_after_disruption = time_series.loc[shock_index+1:]

    # Define lead time's upper tolerated deviation threshold
    lead_time_avg_before_disruption = data_before_disruption.case_lead_time.mean()
    lead_time_std_before_disruption = data_before_disruption.case_lead_time.std()
    tol_deviation = lead_time_std_before_disruption * tol_level
    lead_time_upper_threshold = lead_time_avg_before_disruption + tol_deviation

    # Calculate resilience measure:
    deviation_periods_index = [i for i, v in enumerate(data_after_disruption.case_lead_time.values) if abs(v) > lead_time_upper_threshold]
    if deviation_periods_index:
        deviation_periods_value = [v for i, v in enumerate(data_after_disruption.case_lead_time.values) if
                                   abs(v) > lead_time_upper_threshold]
        deviation_period_index_relevant = extract_first_increasing_sequence(deviation_periods_index)
        deviation_period_value_relevant = [deviation_periods_value[i] for i in deviation_period_index_relevant]

        time_to_impact = deviation_period_index_relevant[0]
        recovery_moment = deviation_period_index_relevant[-1]
        recovery_time = recovery_moment - time_to_impact + 1
        max_deviation_index, max_deviation_value = max(enumerate(deviation_period_value_relevant), key=lambda x: abs(x[1]))
        max_impact = max_deviation_value
        max_impact_moment = max_deviation_index
        # Todo: check in the initial calculation of cum_loss if we account for the tolerated deviation
        cum_loss = np.cumsum(deviation_period_value_relevant)[-1] - lead_time_upper_threshold * len(deviation_period_value_relevant)
    else:
        time_to_impact = 0
        recovery_moment = 0
        recovery_time = 0
        max_impact = 0
        max_impact_moment = 0
        cum_loss = 0

    result = {}
    result[IRAfields.tol_level.value] = tol_level
    result[IRAfields.tol_deviation.value] = tol_deviation
    result[IRAfields.time_to_impact.value] = time_to_impact
    result[IRAfields.time_to_recovery.value] = recovery_moment
    result[IRAfields.recovery_time.value] = recovery_time
    result[IRAfields.max_impact.value] = max_impact
    result[IRAfields.max_impact_moment.value] = max_impact_moment
    result[IRAfields.cum_loss.value] = cum_loss
    result_df = pd.DataFrame(result, index=[resilience_scenario['disruption']])

    return result_df


def generate_process_model(resilience_scenario):

    model_option = resilience_scenario['process_model']['option']
    if model_option == 'model_v0':
        routing_matrix = generate_routing_matrix_version_0()
    else:
        routing_matrix = generate_random_routing_matrix(resilience_scenario['process_model']['num_nodes'])

    return routing_matrix





def plot_time_series(time_series):
    fig, axes = plt.subplots(nrows=len(time_series.columns), ncols=1, figsize=(10, 8))

    # Plot each column in a separate subplot
    for i, column in enumerate(time_series.columns):
        time_series[column].plot(ax=axes[i])
        axes[i].set_ylabel(column)

    plt.tight_layout()
    plt.show()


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
    routing_matrix = generate_process_model(resilience_scenario)
    #visualize_network(routing_matrix)
    num_nodes = len(routing_matrix)

    # Disruption in the arrivals
    Pi = ciw.dists.PoissonIntervals(
        rates=resilience_scenario['arrivals']['rates'],
        endpoints=resilience_scenario['arrivals']['endpoints'],
        max_sample_date=resilience_scenario['arrivals']['max_sample_date']
    )
    dist_arrival = [Pi] + [None] * (num_nodes - 1)

    # Define disruption in the available resources through service rate
    dist_service_rate = [resilience_scenario['service_rate']] * num_nodes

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


def set_resilience_scenario(option: str = 'no_disruption'):

    if option == 'disruption_in_arrivals':
        resilience_scenario = {'process_model': {'option': 'model_v0',
                                                 'num_nodes': 7},
                                'arrivals': {'rates': [1, 5, 1],
                                            'endpoints': [1500, 1520, 2000],
                                            'max_sample_date': 3000},
                               'service_rate': ciw.dists.Exponential(rate=2.0),
                               'server_schedule': 3,
                               'windowing': 10,
                               'tol_level': 0.5,
                               'disruption': option,
                               }

    elif option == 'disruption_in_resources':
        resilience_scenario = {'process_model': {'option': 'model_v0',
                                                 'num_nodes': 7},
                                'arrivals': {'rates': [1, 1, 1],
                                            'endpoints': [1500, 1520, 2000],
                                            'max_sample_date': 3000},
                               #'service_rate': TimeDependentServiceRate(),
                               'service_rate': ciw.dists.Exponential(rate=2.0),
                               'server_schedule': ciw.Schedule(schedule=[[3, 1500], [3, 1520], [3, 3000]]),

                               'windowing': 10,
                               'tol_level': 0.5,
                               'disruption': option,
                               }
    elif option == 'disruption_in_arrivals_and_resources':
        resilience_scenario = {'process_model': {'option': 'model_v0',
                                                 'num_nodes': 7},
                                'arrivals': {'rates': [1, 5, 1],
                                            'endpoints': [1500, 1520, 2000],
                                            'max_sample_date': 3000},
                               #'service_rate': TimeDependentServiceRate(),
                               'service_rate': ciw.dists.Exponential(rate=2.0),
                               'server_schedule': ciw.Schedule(schedule=[[3, 1500], [1, 1520], [3, 3000]]),

                               'windowing': 10,
                               'tol_level': 0.5,
                               'disruption': option,
                               }
    else:
        resilience_scenario = {'process_model': {'option': 'model_v0',
                                                 'num_nodes': 7},
                                'arrivals': {'rates': [4, 4, 4],
                                            'endpoints': [1500, 1520, 2000],
                                            'max_sample_date': 3000},
                               'service_rate': ciw.dists.Exponential(rate=2.0),
                               'server_schedule': 3,
                               'windowing': 10,
                               'tol_level': 0.5,
                               'disruption': option,
                               }

    return resilience_scenario


def estimate_tobe_and_asis_disruption(time_series, feature, resilience_scenario, rate):
    # Define the shock moment
    shock_index = resilience_scenario['arrivals']['endpoints'][0] // resilience_scenario['windowing']

    # Define data before and after the disruption
    data_before_disruption = time_series.loc[:shock_index]
    data_after_disruption = time_series.loc[shock_index+1:]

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



def estimate_change_in_arrivals_on_disruption_site():

    resilience_scenario = set_resilience_scenario(option='disruption_in_arrivals')
    arrival_rates = [1, 2, 3, 4, 5]
    feature = 'case_arrivals'
    resutls_all_df = pd.DataFrame()
    for rate in arrival_rates:
        resilience_scenario['arrivals']['rates'] = [0.5, rate, 0.5]
        network = create_network(resilience_scenario)
        recs_all, system_state = simulate_network(network, resilience_scenario['arrivals']['max_sample_date'])
        event_log_df = create_event_log(recs_all)
        time_series = create_time_series(event_log_df, system_state, resilience_scenario['windowing'])

        time_series.plot()
        plt.show()
        plot_time_series(time_series)

        resutls_df = estimate_tobe_and_asis_disruption(time_series, feature, resilience_scenario, rate)
        resutls_all_df = pd.concat([resutls_all_df, resutls_df], ignore_index=True)
    print(resutls_all_df)
    return resutls_df



def main():

    resilience_scenario = set_resilience_scenario(option='disruption_in_arrivals')
    #resilience_scenario = set_resilience_scenario(option='disruption_in_resources')
    #resilience_scenario = set_resilience_scenario(option='disruption_in_arrivals_and_resources')

    network = create_network(resilience_scenario)
    recs_all, system_state = simulate_network(network, resilience_scenario['arrivals']['max_sample_date'])
    event_log_df = create_event_log(recs_all)
    time_series = create_time_series(event_log_df, system_state, resilience_scenario['windowing'])

    time_series.plot()
    plt.show()
    plot_time_series(time_series)

    resilience_measures = calculate_resilience_measures(time_series, resilience_scenario)
    print(resilience_measures[['time_to_impact', 'recovery_time', 'maximum_impact', 'max_impact_moment', 'cum_loss']])


if __name__ == "__main__":
    #estimate_change_in_arrivals_on_disruption_site()
    main()
