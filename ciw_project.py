import ciw
import matplotlib.pyplot as plt
import random
import networkx as nx
import numpy as np
import pandas as pd
# class TimeDependentDist(ciw.dists.Distribution):
#
#     def sample(self, t, ind=None):
#         if t % 24 < 12.0:
#             return 0.5
#         if t % 24 < 14.0:
#             return 0.25
#         if t % 24 < 20.0:
#             return 0.75
#         return 1.5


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


def create_random_network(num_nodes):
    # Randomly connect nodes with different probabilities
    # routing_matrix = [[random.random() for _ in range(num_nodes)] for _ in range(num_nodes)]
    # transition_prob = 0.8
    # routing_matrix = create_branching_routing_matrix(num_nodes, transition_prob, 0.2)
    routing_matrix = create_random_process_routing_matrix(num_nodes)

    network = ciw.create_network(
        arrival_distributions=[Pi] + [None] * (num_nodes - 1),
        service_distributions=[ciw.dists.Exponential(rate=1.0)] * num_nodes,
        routing=routing_matrix,
        number_of_servers=list(range(1, num_nodes + 1))
    )

    print(routing_matrix)
    visualize_network(routing_matrix)

    return network, routing_matrix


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



Pi = ciw.dists.PoissonIntervals(
    rates=[1, 5, 1],
    endpoints=[500, 520, 1000],
    max_sample_date=1000
)


def create_network():
    # check out: https://ciw.readthedocs.io/en/latest/Reference/parameters.html?highlight=number_of_servers#number-of-servers

    routing_matrix = [
        [0.0, 0.8, 0.0, 0.0, 0.2, 0.0],
        [0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]

    num_nodes = len(routing_matrix)

    network = ciw.create_network(
        arrival_distributions=[Pi] + [None] * (num_nodes - 1),
        service_distributions=[ciw.dists.Exponential(rate=2.0)] * num_nodes,
        routing=routing_matrix,
        #number_of_servers=list(range(1, num_nodes + 1))
        number_of_servers = [1] * num_nodes
    )

    visualize_network(routing_matrix)

    return network


def plot_histogram(data: list):
    plt.hist(data, bins=48, density=False, edgecolor='black', alpha=0.7)

    # Adding labels and title
    plt.xlabel('Values')
    plt.ylabel('Frequency')
    plt.title('Histogram of Values')

    # Display the plot
    plt.show()


def extract_arrival_rate(recs):
    arrivals = [round(r.arrival_date, 1) for r in recs]
    return arrivals



def simulate_network(network, sim_time, seed: int = 1):
    recs_all = []
    ciw.seed(seed)
    Q = ciw.Simulation(network)
    Q.simulate_until_max_time(sim_time)
    recs = Q.get_all_records()
    recs_all.extend(recs)

    return recs_all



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
        case_departure_time = group.ExitTime.max()
        lead_time = case_departure_time - case_arrival_time
        data_record.append([customer_id, case_arrival_time, case_departure_time, lead_time])

    date_records_df = pd.DataFrame(data_record, columns=['case_id', 'arrival', 'departure', 'lead_time'])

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


def calc_active_case(case_arrivals, case_departures):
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


def create_time_series(data, period: int = 10):

    # Crete timeframe given max and min time from the log and a given period
    timeframe = calc_timeframe(data, period)

    # Calculate time series for process features
    case_arrivals = calc_arrivals_or_departures(data, 'arrival', timeframe)
    case_departures = calc_arrivals_or_departures(data, 'departure', timeframe)
    case_active = calc_active_case(case_arrivals, case_departures)
    case_lead_time = calc_average_lead_time(data, 'departure', timeframe)


    # Combine all time series to a dataframe
    time_series_df = pd.concat([case_arrivals, case_active, case_departures, case_lead_time], axis=1)
    time_series_df.columns = ['case_arrivals', 'case_active', 'case_departures', 'case_lead_time']

    return time_series_df



def main():
    # network, routing_matrix = create_random_network(num_nodes)
    network = create_network()
    recs_all = simulate_network(network, 1200)
    event_log_df = create_event_log(recs_all)
    features_per_case = extract_case_features(event_log_df)
    time_series = create_time_series(features_per_case)


if __name__ == "__main__":
    main()
