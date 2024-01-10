import multiprocessing
from functools import partial
from main import calculate_time_series, set_approach_configuration, define_resilience_scenario, paths_to_logs, creat_settings
from packages import utilities as util

def calc_interim_data(log_path, window, resilience_scenario):
    file_path = util.create_path_to_interim_file(log_path, window, resilience_scenario)
    if not file_path.exists():
        print(file_path)
        # Calculated time series for all features in the resilience scenario
        data_object = calculate_time_series(log_path, window, resilience_scenario)

def main(num_cpus=None):
    # Parse arguments
    path_to_log, f_perf, f_disr, f_add = util.parse_arguments()

    # Set approach configurations
    configurations = set_approach_configuration()

    # Set approach input: resilience scenario and paths to logs
    resilience_scenario = define_resilience_scenario(f_perf, f_disr, f_add)

    # Set approach input: paths to logs
    log_paths = paths_to_logs(path_to_log)

    # create approach arguments
    all_settings = creat_settings(log_paths, configurations)

    # Determine the number of CPUs to use
    num_cpus = num_cpus or multiprocessing.cpu_count() - 5

    # Use multiprocessing.Pool for parallel execution
    with multiprocessing.Pool(processes=num_cpus) as pool:
        # Use partial to create a function with fixed arguments for calc_interim_data
        partial_calc_interim_data = partial(calc_interim_data, resilience_scenario=resilience_scenario)

        # Map the function to the list of settings in parallel
        pool.starmap(partial_calc_interim_data,
                     [(setting[0], setting[1]) for settings in all_settings for setting in settings])

if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()

    # Specify the number of CPUs to use, or leave it as None for the default (all available CPUs)
    main(num_cpus=None)  # Change 4 to the desired number of CPUs
