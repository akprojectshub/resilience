import pandas as pd
from itertools import product
from packages import utilities as util  # Assuming you have a util module with necessary functions
import sys
from main import main, save_results, add_approach_config_parameters
from multiprocessing import Pool, cpu_count


def worker(args):
    path_to_log, f_perf, f_disr, f_add, eval_config = args
    diagnostics, forecast_accuracy, irf_results = main(path_to_log, f_perf, f_disr, f_add, eval_config)

    diagnostics = add_approach_config_parameters(diagnostics, eval_config)
    forecast_accuracy = add_approach_config_parameters(forecast_accuracy, eval_config)
    irf_results = add_approach_config_parameters(irf_results, eval_config)

    return diagnostics, forecast_accuracy, irf_results





if __name__ == "__main__":
    # Timing: start
    timing = util.ExecutionTiming()

    # Parse arguments
    path_to_log, f_kpi, f_disr, f_add = util.parse_arguments()
    data_splits = [0.7, 0.6, 0.8]
    exp_smoothings = [0.8, 0.9, 1.0]
    only_base_features = [False, True]
    eval_configs = list(product(data_splits, exp_smoothings, only_base_features))

    args_list = [(path_to_log, f_kpi, f_disr, f_add, eval_config) for eval_config in eval_configs]

    args_list = args_list[:2]

    # Use multiprocessing Pool to parallelize execution
    num_cpus = cpu_count() - 2
    with Pool(processes=num_cpus) as pool:
        results = pool.map(worker, args_list)

    all_diagnostics, all_forecast_accuracy, all_irf_results = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    for diagnostics, forecast_accuracy, irf_results in results:
        all_diagnostics = pd.concat([all_diagnostics, diagnostics])
        all_forecast_accuracy = pd.concat([all_forecast_accuracy, forecast_accuracy])
        all_irf_results = pd.concat([all_irf_results, irf_results])

    save_results(all_diagnostics, 'results_diagnostics')
    save_results(all_forecast_accuracy, 'results_forecast_accuracy')
    save_results(all_irf_results, 'results_ir_analysis')

    timing.report()
    # Close the program
    sys.exit()
