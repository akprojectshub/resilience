FEATURES_P = {'lead_time': ['lead_time', 'par', 'kpi']}
FEATURES_D = {'cl_act_c': ['parts', 100, 'factor']}
FEATURES_A = {}

# Define experiments settings
SETUP = {'1': [0.05, 'SM', 'ct'],
                 '2': [0.05, 'SM', 'ct'],
                 '3': [0.05, 'SM', 'c'],
                 '4': [0.05, 'SM', 'ct'],
                 '5': [0.05, 'SM', 'ct']}


# Define case type per log
case_type_A = 'cl_act_c_parts_Bouw'
case_type_B = 'cl_act_c_parts_Kap'
case_type_C = 'cl_act_c_parts_Milieu_(vergunning)'
case_type_D = 'cl_act_c_parts_Bouw,Handelen_in_strijd_met_regels_RO'
case_type_E = 'cl_act_c_parts_Handelen_in_strijd_met_regels_RO'

CASE_TYPES = {
    '1': [case_type_A, case_type_B, case_type_C],
    '2': [case_type_A, case_type_B, case_type_C],
    '3': [case_type_A, case_type_B, case_type_D],
    '4': [case_type_A, case_type_B, case_type_E],
    '5': [case_type_A, case_type_D, case_type_B]}