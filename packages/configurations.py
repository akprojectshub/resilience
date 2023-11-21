# This file contains all model (hyper)parameters and configuration
import os

###################################################################
# EXECUTION SETTINGS
###################################################################
# 0 - employs default approach settings specified in this file
# 1 - employs settings from the first experiment
# 2 - employs settings from the second experiment
EXPERIMENT = 0

###################################################################
# RESILIENCE SCENARIO
###################################################################
RESILIENCE_SCENARIO = {}
FEATURES_P = {'lead_time': ['lead_time', 'par', 'kpi']}
FEATURES_D = {'act_c': ['active_cases', 'par', 'factor'],
              'arr_r': ['arrival_rate', 'par', 'factor'],
              'act_r': ['active_resources', 'par', 'factor'],}
FEATURES_A = {}

###################################################################
# HYPERPARAMETERS
###################################################################
#WINDOWS = ['D', '4D', 'W', 'SM', 'M']
#PERCENTILES = [0.01, 0.05, 0.1, 0.15, 0.2]
#TRENDS = ["n", "c", "ct"]


###################################################################
# HYPERPARAMETERS for the baseline AR model
###################################################################
# # M1
# WINDOWS = ['4D']
# PERCENTILES = [0.01]
# TRENDS = ["c"]
# # M2
# WINDOWS = ['W']
# PERCENTILES = [0.01]
# TRENDS = ["ct"]
# # M3
# WINDOWS = ['W']
# PERCENTILES = [0.01]
# TRENDS = ["c"]
#
# # M4
# WINDOWS = ['4D']
# PERCENTILES = [0.2]
# TRENDS = ["c"]
# # M5
# WINDOWS = ['4D']
# PERCENTILES = [0.1]
# TRENDS = ["ct"]


#WINDOWS = ['SM']
#PERCENTILES = [0.2]
#TRENDS = ["c"]

###################################################################
# GLOBAL VARIABLES
###################################################################
FILE_NAME = 'na'
INTERIM_USE = True
INTERIM_SAVE = True
PLOTTING = False

###################################################################
# TIMEFRAMING
###################################################################
# The configuration allows to consider only certain log period
# Use examples:
# TIMEFRAMING = {'start': '2011-04-01 00:00:00+00:00', 'end': '2012-03-31 00:00:00+00:00'}
# TIMEFRAMING = {'start': '2013-01-01 00:00:00+00:00', 'end': '2013-12-31 00:00:00+00:00'}
# TIMEFRAMING = {'start': '2010-10-01 00:00:00+00:00', 'end': '2012-04-30 00:00:00+00:00'}
# TIMEFRAMING = {'start': '2012-05-01 00:00:00+00:00', 'end': '2013-12-31 00:00:00+00:00'}
TIMEFRAMING = {}

###################################################################
# DEFAULT DIRECTORIES
###################################################################
# A general input folder for the event logs in xes-format for the main script
DEFAULT_INPUT_DIR = os.path.join("input")
# default output folder for any approach execution
DEFAULT_OUTPUT_DIR = os.path.join("output")
# default directory for interim calculation
INTERIM_CALC_DIR = os.path.join("interim")

###################################################################
# DEFAULT ABBREVIATIONS FOR FEATURES
###################################################################
lead_time = 'lead_time'
active_cases = 'act_c'
arrival_rate = 'arr_r'
active_resources = 'act_r'
time = 'time'

###################################################################
# DEFAULT RESILIENCE SCENARIO
###################################################################
f_performance = {lead_time}
f_disruption = {active_cases, arrival_rate, active_resources}
f_additional = {}

###################################################################
# EVENT LOG DEFAULT ATTRIBUTE NAMES
###################################################################
DEFAULT_RESOURCE_ATTR = 'org:resource'
DEFAULT_EVENT_ATTR = 'concept:name'
DEFAULT_CASE_ATTR = 'concept:name'
DEFAULT_TIMESTAMP_ATTR = 'time:timestamp'