#####################################################.
#      This file contains the argument parser       #
#####################################################.

import copy
import sys

# ROBERT owns the CV defaults; never inherit them from scikit-learn.
DEFAULT_CV_FOLDS = 5
DEFAULT_CV_REPEATS = 10

var_dict = {
    "varfile": None,
    "command_line": False,
    "extra_cmd": '',
    "curate": False,
    "generate": False,
    "predict": False,
    "verify": False,
    "aqme": False,
    "report": False,
    "cheers": False,
    "checkml": False,
    "seed": 0,
    "destination": None,
    "csv_name" : '',
    "csv_test": '',
    "y" : '',
    "discard" : [],
    "ignore" : [],
    "categorical" : "onehot",
    "corr_filter_x" : True,
    "corr_filter_y" : False,
    "rfecv_filter" : True,
    "std" : True,
    # deprecated, no effect: kept only so old command lines/YAML files that pass it still run
    "desc_thres" : 25,
    "thres_y" : 0.001,
    "thres_x" : 0.7,
    "test_set" : 0.2,
    "auto_test" : True,
    "auto_type": True,
    "auto_fill": True,
    "model" : ['RF','GB','NN','MVL'],
    "eval_model" : 'MVL',
    "model_obj" : None,
    "model_file" : '',
    "trust_artifacts": False,
    "model_params" : '',
    "type" : "reg",
    "split" : "auto",
    "replicate_policy": "drop_exact",
    "group_column": "",
    "smiles_column": "",
    "time_column": "",
    "nprocs": 8,
    "ml_workers": 4,
    "output_mode": "full",
    "explanations": True,
    "error_type" : "rmse",
    "pfi_epochs" : 5,
    "pfi_threshold" : 0.2,
    "pfi_filter" : True,
    "pfi_max" : 0,
    "pfi_mode": "auto",
    "pfi_importance": "auto",
    "pfi_retune": 0,
    "pfi_tolerance": 0.01,
    "init_points" : 10,
    "n_iter" : 10,
    "nn_control": True,
    "screening_controls": True,
    "expect_improv" : 0.05,
    "mvl_search": True,
    "mvl_candidates": True,
    "mvl_max_subsets": 256,
    "mvl_exhaustive_max": 8,
    "mvl_finalists": 8,
    "mvl_tolerance": 0.01,
    "mvl_refine": True,
    "mvl_curation": "light",
    "mvl_pfi_mode": "validate",
    "kfold" : DEFAULT_CV_FOLDS,
    "repeat_kfolds" : DEFAULT_CV_REPEATS,
    "alpha" : 0.05,
    "params_dir" : '',
    "all_models" : True,
    "t_value" : 2,
    "shap_show" : 10,
    "pfi_show" : 10,
    "names" : '',
    "qdescp_keywords" : '',
    "descp_lvl": "interpret",
    "report_modules" : ['AQME','CURATE','GENERATE','VERIFY','PREDICT'],
    "debug_report": False,
    # Internal API/BO uncertainty options. Normal ROBERT workflows leave them unused.
    "_api_predict": False,
    "_api_retain": [],
    "conformal_enable": True,
    "conformal_calib_frac": 0.15,
    "conformal_coverage": 0.9,
}


# part for using the options in a script or jupyter notebook
class options_add:
    pass


def set_options(kwargs):
    # set default options and options provided
    options = options_add()
    # dictionary containing default values for options

    for key in var_dict:
        vars(options)[key] = copy.deepcopy(var_dict[key])
    for key in kwargs:
        if key in var_dict:
            vars(options)[key] = kwargs[key]
        elif key.lower() in var_dict:
            vars(options)[key.lower()] = kwargs[key]
        else:
            print("Warning! Option: [", key,":",kwargs[key],"] provided but no option exists, try the online documentation to see available options for each module.",)
            raise ValueError(f'Unknown ROBERT option: {key}')

    return options
