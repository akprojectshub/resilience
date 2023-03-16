# Assessing Business Process Resilience through Data-driven Quantification of Disruption Impact
<sub>
written by <a href="mailto:alexander.kraus@uni-mannheim.de">Alexander Kraus</a><br />
</sub>

## About
This repository contains the prototype of the approach and details on the data collection, experiment configurations, 
and raw results presented in (paper under review)
*Alexander Kraus, Jana-Rebecca Rehse, Han van der Aa (2022). 'Assessing Business Process Resilience through Data-driven Quantification of Disruption Impact.'<br>*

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


## References
* [pm4py](https://pm4py.fit.fraunhofer.de)
* [BPIC 2015](https://doi.org/10.4121/uuid:31a308ef-c844-48da-948c-305d167a0ec1)
