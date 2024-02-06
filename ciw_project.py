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


def create_network():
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
        service_distributions=[ciw.dists.Exponential(rate=1.0)] * num_nodes,
        routing=routing_matrix,
        number_of_servers=list(range(1, num_nodes + 1))
    )

    visualize_network(routing_matrix)

    return network


def plot_arrivals_hist(data: list):
    plt.hist(data, bins=48, density=False, edgecolor='black', alpha=0.7)

    # Adding labels and title
    plt.xlabel('Values')
    plt.ylabel('Frequency')
    plt.title('Histogram of Values')

    # Display the plot
    plt.show()


def simulate_network(network, sim_time, n_runs):
    all_arrivals = []
    for trial in range(n_runs):
        ciw.seed(trial)
        Q = ciw.Simulation(network)
        Q.simulate_until_max_time(sim_time)
        recs = Q.get_all_records()
        arrivals = [round(r.arrival_date, 1) for r in recs]
        print(f"Run: {trial}, arrivals: {len(arrivals)}")
        print(arrivals)
        print()
        all_arrivals.extend(arrivals)

    arrivals_avg = round(len(all_arrivals) / n_runs, 1)
    print(f"Avg. arrivals: {arrivals_avg}")
    plot_arrivals_hist(all_arrivals)


    return recs

Pi = ciw.dists.PoissonIntervals(
    rates=[1, 10],
    endpoints=[500, 550],
    max_sample_date=10000
)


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

    return event_log


def main():
    num_nodes = 5  # Change the number of nodes as needed
    # network, routing_matrix = create_random_network(num_nodes)
    network = create_network()
    recs = simulate_network(network, 1000, n_runs=1)
    event_log_data = create_event_log(recs)



if __name__ == "__main__":
    main()
