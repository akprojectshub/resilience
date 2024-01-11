# Assessing Business Process Resilience through Data-driven Quantification of Disruption Impact
<sub>
written by <a href="mailto:alexander.kraus@uni-mannheim.de">Alexander Kraus</a><br />
</sub>

## About Repository
This repository contains the prototype of the approach and details on the data collection, experiment configurations, 
and raw results presented in (paper under review)
*Alexander Kraus, Jana-Rebecca Rehse, Han van der Aa (2023). 'Assessing Business Process Resilience through Data-driven Quantification of Disruption Impact.'<br>*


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

![image description](/fig_process_resilience_repo.svg)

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
We evaluated our approach based on real-life event logs, in which we assessed 
the validity of the approach through the analysis of forecast accuracy of the obtained statistical model (Experiment 1)
and the capabilities of our data-driven approach to measuring business
process resilience (Experiment 2.1 and 2.2).

The reported evaluation results are stored in the folder 'evaluation'.

## Repository Structure
```
evaluation
   |-- .gitkeep
   |-- experiment_1
   |-- experiment_2
input
   |-- .gitkeep
interim
   |-- .gitkeep
   |-- calc_interim_data.py
output
   |-- .gitkeep
packages
   |-- axillary_classes.py
   |-- configurations.py
   |-- diagnostics.py
   |-- feature_calc.py
   |-- forecast_evaluation.py
   |-- impulse_response_analysis.py
   |-- impulse_response_evaluation.py
   |-- process_features.py
   |-- utilities.py
   |-- visualization.py
fig_process_resilience_repo.svg
requirements.txt
.gitignore
README.md
evaluate_experiment_1.py
main.py
```

## References
* [pm4py](https://pm4py.fit.fraunhofer.de)
* [BPIC 2015](https://doi.org/10.4121/uuid:31a308ef-c844-48da-948c-305d167a0ec1)
