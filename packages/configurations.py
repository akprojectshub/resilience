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
WINDOWS = ['SM']
PERCENTILES = [0.01, 0.05, 0.1, 0.15, 0.2]
TRENDS = ["n", "c", "ct"]


###################################################################
# GLOBAL VARIABLES
###################################################################
FILE_NAME = 'na'
INTERIM_USE = True
INTERIM_SAVE = True
PLOTTING = False

###################################################################
# EVALUATION PARAMETERS
###################################################################
DATA_SPLIT = 1.0
EXP_SMOOTHING = 0.8
ONLY_BASE_FEATURES = True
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
#INTERIM_CALC_DIR = os.path.join("interim", "opt")
#INTERIM_CALC_DIR = os.path.join("interim")
INTERIM_CALC_DIR = os.path.join("interim", "experiment_2_2")

###################################################################
# DEFAULT ABBREVIATIONS FOR FEATURES
###################################################################
lead_time = 'lead_time_03'
active_cases = 'act_c'
active_case_types = 'act_c_types'
arrival_rate = 'arr_r'
active_resources = 'act_r_unique'
time = 'time'

###################################################################
# DEFAULT RESILIENCE SCENARIO
###################################################################
f_performance = {lead_time}
#f_disruption = {active_cases, arrival_rate, active_resources}
f_disruption = {active_case_types}
f_additional = {}

###################################################################
# EVENT LOG DEFAULT ATTRIBUTE NAMES
###################################################################
DEFAULT_RESOURCE_ATTRS = ['org:resource', 'org:group', 'org:role']

DEFAULT_EVENT_ATTR = 'concept:name'
DEFAULT_CASE_ATTR = 'concept:name'
DEFAULT_TIMESTAMP_ATTR = 'time:timestamp'


###################################################################
# EXPERIMENT 2.2: THREE MOST FREQUENT CASE TYPES PER LOG
###################################################################
case_type_A = 'Bouw'
case_type_B = 'Kap'
case_type_C = 'Milieu (vergunning)'
case_type_D = 'Bouw,Handelen in strijd met regels RO'
case_type_E = 'Handelen in strijd met regels RO'

CASE_TYPES = {
    '1': [case_type_A, case_type_B, case_type_C],
    '2': [case_type_A, case_type_B, case_type_C],
    '3': [case_type_A, case_type_B, case_type_D],
    '4': [case_type_A, case_type_B, case_type_E],
    '5': [case_type_A, case_type_D, case_type_B]}