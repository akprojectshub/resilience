# Assessing Business Process Resilience through Data-driven Quantification of Disruption Impact
<sub>
written by <a href="mailto:alexander.kraus@uni-mannheim.de">Alexander Kraus</a><br />
</sub>

## About Repository
This repository contains the prototype of the approach and details on the data collection, experiment configurations, 
and raw results presented in (paper under review)
*Alexander Kraus, Jana-Rebecca Rehse, Han van der Aa (2022). 'Assessing Business Process Resilience through Data-driven Quantification of Disruption Impact.'<br>*


## About Research

### Context
Process resilience refers to this ability of an organizational process to deal with a disruption and recover from it.
As a means to ensure consistent performance despite the occurrence of disruptions, being resilient is thus a
core competence for organizations. In this regard, the first key step towards achieving resilience is for organizations
to understand how resilient their processes actually are, which involves assessing how they respond to different
kinds of disruptions.

### Problem
Although recognized as important, few works focus on such resilience assessment, thus barring organizations from 
gaining the necessary insights into how much their processes are affected by disruptions and how long it takes them to recove

### Solution
We propose an approach that assesses process resilience in a data-driven and fully-automated manner, 
requiring just an event log as input. For a potential disruption, such as a sudden drop in resources or an increase in
cases, our approach quantifies the disruption’s impact on process performance according to four measures:
1. Time-to-impact
2. Recovery time
3. Maximal performance deviation
4. Cumulative performance loss,

which jointly characterize the duration and severity of the disruption’s impact.

![image description](/figures/fig_process_resilience_repo.svg)

## Setup and Usage

### Installation instructions
The following steps provide instructions on how to install and run the approach (check the 'configuration.py' file in the folder 'packages':
1. Upgrade your python version to >= 3.9 or later (the project was built and tested with python 3.9)
2. Create a virtual environment for the project (optional)
3. Install the dependencies in 'requirements.txt' using pip command: <code> pip install -r requirements.txt </code>


## Directories
The following default directories are used by the approach:
* DEFAULT_INPUT_DIR = 'input/', is used as a general input folder for the event logs in xes-format for the main script
* DEFAULT_OUTPUT_DIR = 'output/', is used as an output folder for any approach execution
* INTERIM_CALC_DIR = 'interim/', is used as a folder to store interim calculation data to speed up a repeated execution (if parameter 'interim' from 'packages/configuration' is set to 'on')

## Usage 
The next steps describe how to apply the approach:
1. Place your event log in xes-format into the DEFAULT_INPUT_DIR
2. Configure the parameter settings in <code>project_packages/configurations.py</code> (if needed)
3. Run the project using <code>python main.py</code>

## Evaluation
We evaluated our approach based on the five real-life event logs from the BPI Challenge 2015, each capturing a permit 
application process at a Dutch municipality. The nature of these logs makes them highly suitable for our work because 
they allow us to assess and compare the resilience of the same process across different municipalities,
accounting for differences in its execution and implementation.

To obtain our evaluation results:
1. Unpack the zipped event logs in the folder 'input/'
2. Set the parameter 'EXPERIMENT' in the file 'packages/configurations.py' to 1 or 2
3. Run the project using <code>python main.py</code>

The evaluation results are stored in the folder 'evaluation/results'.

## Reproducibility
To reproduce the experiment results reported in the paper:
1. extract event logs stored in the zip-file 'evaluation_logs.zip' into the folder DEFAULT_INPUT_DIR
2. execute <code>table_1_log_properties.py</code> from 'evaluation/statistics' to obtain Table 1 with log properties
3. set the parameter EXPERIMENT in 'package/configurations' to '1' and execute <code>python main.py</code> to obtain results 
of the first experiment in Table 2 (four resilience measures)
4. execute <code>python table_2_experiment_1.py</code> from 'evaluation/statistics' to obtain statistics from Table 2
5. set the parameter EXPERIMENT in 'package/configurations' to '2' and execute <code>python main.py</code> to obtain results 
of the second experiment in Table 3 (four resilience measures)
6. execute <code>tpython table_3_experiment_2.py</code> from 'evaluation/statistics' to obtain statistics from Table 3

## Repository Structure
```
├── evaluation
│   ├── experiment_setups
│   │   ├── experiment_1_setup.py
│   │   ├── experiment_2_setup.py
│   ├── results
│   │   │   ├── experiment_1_console.txt
│   │   │   ├── experiment_1_resilience_raw.txt
│   │   │   ├── experiment_1_table_2_avg_sd_cv.csv
│   │   │   ├── experiment_2_console.txt
│   │   │   ├── experiment_2_resilience_raw.txt
│   │   │   ├── experiment_2_table_3_avg_sd_cv.csv
│   │   │   ├── table_1_log_properties.csv
│   ├── statistics_calc
│   │   │   ├── table_1_log_properties.py
│   │   │   ├── table_2_experiment_1.py
│   │   │   ├── table_3_experiment_2.py
├── figures
│   ├── fig_approach_overview.pdf
│   ├── fig_process_resilience_curve.pdf
│   ├── fig_process_resilience_measures.pdf
│   ├── fig_process_resilience_real_life_curve.pdf
│   ├── fig_process_resilience_repo.svg
│   ├── fig_time_series_wucd_detection.pdf
├── input
│   ├── evaluation_logs.zip
├── interim
├── output
├── packages
│   ├── configuration.py
│   ├── diagnostics.py
│   ├── process_features.py
│   ├── utilities.py
│   ├── visualization.py
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

## References
* [pm4py](https://pm4py.fit.fraunhofer.de)
* [BPIC 2015](https://doi.org/10.4121/uuid:31a308ef-c844-48da-948c-305d167a0ec1)
