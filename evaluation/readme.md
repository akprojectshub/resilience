


## Reproducibility
To reproduce evaluation results, do the following adjustments in the 'package.configurations' file:

### Experiment 1
* Set 'DEFAULT_INPUT_DIR' to 'os.path.join("evaluation", "experiment_1", "input_logs")'
* Set the 'WINDOWS' hyperparamater to '['D', '4D', 'W', 'SM', 'M']'
* Set 'ONLY_BASE_FEATURES' to 'False'

After that, execute the 'evaluate_experiment_1.py' script

### Experiment 2
* Set 'DEFAULT_INPUT_DIR' to 'os.path.join("evaluation", "experiment_2", "input_logs")'
* Set the 'WINDOWS' hyperparamater to '['SM']' (default option is '['D', '4D', 'W', 'SM', 'M']')
* Set 'ONLY_BASE_FEATURES' to 'True'

In addition, set the following resilience scenario:
* For Experiment 2.1
  * f_performance = {lead_time}
  * f_disruption = {active_cases, arrival_rate, active_resources}
  * f_additional = {}
* For Experiment 2.2
  * f_performance = {lead_time}
  * f_disruption = {active_case_types}
  * f_additional = {}

After that, execute the 'main.py' script

Note: to spead up calculations, the use of the interim data is possible (if the data is available):
* Set 'INTERIM_USE' and 'INTERIM_SAVE' to 'True' to enable the use of interim data
* Set 'INTERIM_CALC_DIR' to:
  * 'os.path.join("interim", "experiment_2_1")' for Experiment 2.1
  * 'os.path.join("interim", "experiment_2_2")' for Experiment 2.2


## Repository Structure
```
evaluation
   |-- .gitkeep
   |-- experiment_1
   |   |-- data_collection
   |   |   |-- BPIC11.zip
   |   |   |-- BPIC15_1.zip
   |   |   |-- BPIC15_2.zip
   |   |   |-- BPIC15_3.zip
   |   |   |-- BPIC15_4.zip
   |   |   |-- BPIC15_5.zip
   |   |   |-- Help_desk.zip
   |   |   |-- Hospital_billing.zip
   |   |   |-- Traffic_fine.zip
   |   |-- data_collection_stat
   |   |   |-- data_collection_statistics.py
   |   |   |-- table_1_log_properties.csv
   |   |   |-- table_1_log_properties.tex
   |   |-- results_1
   |   |   |-- raw
   |   |   |   |-- experiment_1_create_model_accuracy_report.py
   |   |   |   |-- model_accuracy_report.tex
   |   |   |   |-- results_forecast_accuracy.csv
   |   |   |   |-- results_ir_analysis.csv
   |   |   |-- results_forecast_accuracy.xlsx
   |-- experiment_2
   |   |-- data_collection
   |   |   |-- BPIC15_1.zip
   |   |   |-- BPIC15_2.zip
   |   |   |-- BPIC15_3.zip
   |   |   |-- BPIC15_4.zip
   |   |   |-- BPIC15_5.zip
   |   |-- results_2_1
   |   |   |-- experiment_2_1.tex
   |   |   |-- experiment_2_1_report.py
   |   |   |-- experiment_2_1_stat.py
   |   |   |-- experiment_2_2_stat.tex
   |   |   |-- raw
   |   |   |   |-- results_ir_analysis.csv
   |   |-- results_2_2
   |   |   |-- experiment_2_2.tex
   |   |   |-- experiment_2_2_report.py
   |   |   |-- experiment_2_2_stat.tex
   |   |   |-- raw
   |   |   |   |-- results_forecast_accuracy.csv
   |   |   |   |-- results_ir_analysis.csv
```