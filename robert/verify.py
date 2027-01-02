"""
Parameters
----------

    destination : str, default=None,
        Directory to create the output file(s).
    varfile : str, default=None
        Option to parse the variables using a yaml file (specify the filename, i.e. varfile=FILE.yaml).  
    params_dir : str, default=''
        Folder containing the database and parameters of the ML model to analyze.
    seed : int, default=0
        Random seed used in the ML predictor models and other protocols.
    kfold : int, default=5
        Number of random data splits for the cross-validation of the models. 
    repeat_kfolds : int, default=10
        Number of repetitions for the k-fold cross-validation of the models.

"""
#####################################################.
#        This file stores the VERIFY class          #
#           used for ML model analysis              #
#####################################################.

from robert._internal.reproducibility import reproducible
from pathlib import Path
from robert._internal._output import staged_output

import os
import time
import copy
import json
import numpy as np
from statistics import mode
from sklearn.cluster import KMeans
from robert._internal._randomization import (
    RANDOMIZATION_SEEDS, RANDOMIZATION_LOG_PREFIX, evaluate_control,
)
from robert.utils import (load_variables,
    load_db_n_params,
    load_n_predict,
    finish_print,
    get_prediction_results,
    print_pfi,
    plot_metrics,
    repeated_kfold_cv,
    build_params_dirs,
    Logger
)


class _ClusterMeanBaseline:
    '''
    Trivial baseline used by verify.cluster_test(): clusters the X descriptors into two groups
    with KMeans and predicts each point with its own cluster's training-y mean. Follows the
    same fit()/predict() interface as the real sklearn models so it can be dropped straight
    into repeated_kfold_cv() and evaluated out-of-fold exactly like the real model, making its
    RMSE directly comparable to CV_score.
    '''

    def __init__(self, random_state=0):
        self.random_state = random_state

    def fit(self, X, y):
        self.kmeans = KMeans(n_clusters=2, random_state=self.random_state, n_init=10)
        labels = self.kmeans.fit_predict(X)
        y = np.asarray(y)
        self.cluster_means = {label: y[labels == label].mean() for label in set(labels)}
        return self

    def predict(self, X):
        labels = self.kmeans.predict(X)
        return np.array([self.cluster_means[label] for label in labels])


# thresholds for passing tests in VERIFY
thres_test_pass = 0.3
thres_test_unclear = 0.15

# MVL baseline comparison (not scored): the model is "better" than a plain linear baseline when
# the baseline's CV error is this fraction worse than the model's, "similar" within +-this
# fraction, and the baseline is "better" when its error is this fraction lower
thres_mvl_baseline = 0.15

# Report advice uses this independently of whether a baseline is evaluated.
_LINEAR_MODEL_CODES = {'MVL', 'RIDGE', 'LOGISTIC'}


def _is_linear_model(model_name):
    """Recognize linear estimators when choosing model-complexity advice."""
    from sklearn import linear_model
    name = str(model_name or '').strip()
    return name.upper() in _LINEAR_MODEL_CODES or name in getattr(linear_model, '__all__', [])


def _is_baseline_model(model_name, pred_type='reg'):
    """Whether the evaluated estimator is the baseline itself, rather than a competitor."""
    name = str(model_name or '').strip().rsplit('.', 1)[-1].upper()
    return name in ({'MVL', 'LINEARREGRESSION'} if str(pred_type).lower() == 'reg'
                    else {'LOGISTIC', 'LOGISTICREGRESSION'})


def linear_baseline_code(pred_type):
    '''
    ROBERT code and display name of the plain linear baseline: MVL (LinearRegression) for
    regression, LOGISTIC (LogisticRegression) for classification
    '''

    return ('MVL','MVL') if str(pred_type).lower() == 'reg' else ('LOGISTIC','Logistic')


class verify:
    """
    Class containing all the functions from the VERIFY module.

    Parameters
    ----------
    kwargs : argument class
        Specify any arguments from the VERIFY module (for a complete list of variables, visit the ROBERT documentation)
    """

    @reproducible
    @staged_output('verify')
    def __init__(self, **kwargs):

        start_time = time.time()

        # load default and user-specified variables
        self.args = load_variables(kwargs, "verify")

        # if params_dir = '', the program performs the tests for the No_PFI and PFI folders
        # (or, with --all_models, for every model staged under GENERATE/All_models)
        params_dirs, suffixes, suffix_titles, model_names = build_params_dirs(self)

        # --all_models: each model gets its own VERIFY_{model}_data.dat instead of merging
        # every model's output into one shared log, where REPORT would have no reliable way
        # to tell which lines belong to which model. The original shared log (already holds
        # the run header from load_variables) is closed right away in that case.
        default_log = self.args.log
        if any(m is not None for m in model_names):
            default_log.finalize()

        # model_names repeats each model once per PFI variant (No_PFI then PFI) - only
        # open a new Logger when the model actually changes, otherwise the PFI pass would
        # re-open (and truncate, Logger uses mode 'w') the same file the No_PFI pass just
        # wrote, silently discarding the No_PFI block
        current_model = None
        model_time_start = None
        model_durations = {}
        randomization_records = {}
        for (params_dir,suffix,suffix_title,model_name) in zip(params_dirs,suffixes,suffix_titles,model_names):
            if os.path.exists(params_dir):

                if model_name is not None and model_name != current_model:
                    if self.args.log is not default_log:
                        self.args.log.finalize()
                    if current_model is not None:
                        model_durations[current_model] = time.time() - model_time_start
                    self.args.log = Logger(self.args.destination / f'VERIFY_{model_name}', 'data')
                    current_model = model_name
                    model_time_start = time.time()

                _ = print_pfi(self,params_dir)

                # load the Xy databse and model parameters
                Xy_data, model_data, suffix_title = load_db_n_params(self,params_dir,suffix,suffix_title,"verify",True)

                # Assessment uses the metrics calibrated for the CheckML score, independently
                # of the objective used by GENERATE. Keep the saved optimization options intact.
                model_data = model_data.copy()
                optimization_metric = model_data['error_type'].lower()
                model_data['error_type'] = 'rmse' if model_data['type'].lower() == 'reg' else 'mcc'
                if optimization_metric != model_data['error_type']:
                    self.args.log.write(
                        f"\n   o Verification uses {model_data['error_type'].upper()} "
                        f"(optimization objective: {optimization_metric.upper()})."
                    )

                # ymean_test/yshuffle_test/onehot_test/cluster_test below each need their own
                # untouched copy of the freshly-loaded data (onehot_test in particular mutates
                # X_train_scaled in place, and load_n_predict() right below adds CV-result keys
                # to Xy_data) - snapshot it now with a deep copy instead of re-reading and
                # reprocessing the same CSVs (plus the external test set, if any) from disk
                # 4 more times just to get a clean copy
                Xy_data_pristine = copy.deepcopy(Xy_data)

                # this dictionary will keep the results of the tests
                verify_results = {'error_type': model_data['error_type']}

                # Ordinary CV plus task-specific validation; classification never
                # incorporates the internal test rows into its leverage holdout.
                Xy_data = load_n_predict(self, model_data, Xy_data, BO_opt=True, verify_job=True)
                verify_results['CV_score'] = Xy_data[f'{verify_results["error_type"]}_train']
                if model_data['type'].lower() == 'reg':
                    verify_results['sorted_CV_score'] = Xy_data[f'{model_data["error_type"]}_train_sorted_CV']
                    verify_results[f'r2_train_sorted_CV'] = [float(f"{val:.2f}") for val in Xy_data[f'r2_train_sorted_CV']]
                    verify_results[f'mae_train_sorted_CV'] = [float(f"{val:.2f}") for val in Xy_data[f'mae_train_sorted_CV']]
                    verify_results[f'rmse_train_sorted_CV'] = [float(f"{val:.2f}") for val in Xy_data[f'rmse_train_sorted_CV']]
                elif model_data['type'].lower() == 'clas':
                    verify_results['classification_validation'] = Xy_data['classification_validation']
                    for metric in ('acc', 'f1', 'mcc'):
                        verify_results[f'{metric}_leverage'] = Xy_data[f'{metric}_leverage']
                    verify_results['leverage_reconstructed'] = 'classification_validation' not in model_data

                # Constant baseline comparison (diagnostic only; never penalized).
                verify_results = self.ymean_test(verify_results,copy.deepcopy(Xy_data_pristine),model_data)

                # calculate scores for the y-shuffle test
                verify_results = self.yshuffle_test(verify_results,copy.deepcopy(Xy_data_pristine),model_data)

                # Independently shuffled columns: an unscored random-descriptor baseline.
                verify_results = self.xshuffle_test(verify_results, Xy_data_pristine, model_data)

                # one-hot test (check that if a value isnt 0, the value assigned is 1)
                verify_results = self.onehot_test(verify_results,copy.deepcopy(Xy_data_pristine),model_data)

                # two-cluster-mean test (flags datasets that are really just two separated
                # point clouds, where a model can look good while only learning "which side
                # of the gap is this point on")
                verify_results = self.cluster_test(verify_results,copy.deepcopy(Xy_data_pristine),model_data)

                # comparison with a plain linear (MVL) baseline - shown next to the tests above
                # but not scored: a model that is no better than MVL isn't flawed, it's just
                # more complex than the data justify
                verify_results = self.mvl_baseline_test(verify_results,copy.deepcopy(Xy_data_pristine),model_data)

                # analysis of results
                results_print,verify_results,verify_metrics = self.analyze_tests(verify_results)
                randomization_records.setdefault(model_name or 'best', {})[
                    suffix_title.replace('_', ' ')] = verify_results['randomization_controls']

                # Export the complete chart without a redundant in-image heading.
                from robert._internal._presentation import figures_enabled
                print_ver = (plot_metrics(model_data,suffix_title,verify_metrics,verify_results,
                                         destination=self.args.destination)
                             if figures_enabled(self) else '')

                # print and save results
                _ = self.print_verify(results_print,verify_results,print_ver,model_data)

        (self.args.destination / 'randomization_diagnostics.json').write_text(
            json.dumps({'schema_version': 1, 'models': randomization_records}, indent=2, allow_nan=False),
            encoding='utf-8')

        # --all_models: each model gets its own "Time VERIFY" line reflecting only the time
        # spent processing that model (not the cumulative time for every model), since each
        # model's own PDF report should show its own VERIFY duration. finish_print() can't be
        # reused here because it always measures from the original start_time (the whole
        # multi-model run), and it also only writes into whichever log is CURRENTLY open (the
        # last model processed) - every other model's log needs its line appended separately
        # to its own (already-closed) file
        if current_model is not None:
            model_durations[current_model] = time.time() - model_time_start
            for m, duration in model_durations.items():
                if m == current_model:
                    continue
                with open(self.args.destination / f'VERIFY_{m}_data.dat', 'a', encoding='utf-8') as f:
                    f.write(f"\nTime VERIFY: {round(duration, 2)} seconds\n")
            self.args.log.write(f"\nTime VERIFY: {round(model_durations[current_model], 2)} seconds\n")
            self.args.log.finalize()
        else:
            _ = finish_print(self,start_time,'VERIFY')


    def ymean_test(self,verify_results,Xy_data,model_data):
        '''
        Calculate the accuracy of the model when using a flat line of predicted y values. For 
        regression, the mean of the y values is used. For classification, the value that is
        predicted more often is used.
        '''

        Xy_ymean = Xy_data.copy()   
        if model_data['type'].lower() == 'reg':
            y_mean_array = np.ones(len(Xy_ymean['y_train']))*(Xy_ymean['y_train'].mean())
            Xy_ymean['r2_train'], Xy_ymean['mae_train'], Xy_ymean['rmse_train'] = get_prediction_results(model_data,Xy_ymean['y_train'],y_mean_array)
        
        elif model_data['type'].lower() == 'clas':
            y_mean_array = np.ones(len(Xy_ymean['y_train']))*mode(Xy_ymean['y_train'])
            Xy_ymean['acc_train'], Xy_ymean['f1_train'], Xy_ymean['mcc_train'] = get_prediction_results(model_data,Xy_ymean['y_train'],y_mean_array)

        verify_results['y_mean'] = Xy_ymean[f'{verify_results["error_type"]}_train']

        return verify_results


    def yshuffle_test(self,verify_results,Xy_data,model_data):
        """Use the mean of five target permutations for the single existing penalty."""
        return self.randomization_test(verify_results, Xy_data, model_data, 'y_shuffle')


    def xshuffle_test(self, verify_results, Xy_data, model_data):
        """Five independent-column permutations; diagnostic comparison, no score penalty."""
        return self.randomization_test(verify_results, Xy_data, model_data, 'x_shuffle')


    def randomization_test(self, verify_results, Xy_data, model_data, kind):
        measured = evaluate_control(self, Xy_data, model_data, kind)
        verify_results[kind] = measured['mean']
        verify_results[f'{kind}_sd'] = measured['sd']
        verify_results[f'{kind}_values'] = measured['values']
        controls = verify_results.setdefault('randomization_controls', {
            'seeds': list(RANDOMIZATION_SEEDS), 'metric': verify_results['error_type'],
            'cv_score': float(verify_results['CV_score']),
        })
        controls[kind] = {**measured, 'scored': kind == 'y_shuffle'}
        return verify_results


    def onehot_test(self,verify_results,Xy_data,model_data):
        '''
        Calculate the accuracy of the model when using one-hot models. Continuous descriptors
        are binarized by their own median (value >= median -> 1, else -> 0) - not by "== 0",
        which only binarizes descriptors that already contain literal zeros and silently
        collapses any strictly-positive continuous descriptor (e.g. a molecular weight) into
        a constant, useless column instead of a genuine two-way split.

        If any descriptor of the model already has exactly 2 unique values, the test is skipped
        (marked N/A, like the cluster test in classification). Binarizing can't remove information
        from such a descriptor, so the "onehot" model keeps everything that descriptor carries and
        can still predict as well as the original model - the test would then fail without the
        model being flawed (i.e. a model driven by a 0/1 flag, or a dataset of on/off features).
        A constant descriptor (1 value) carries no information at all, so it doesn't disable the
        test (it's dropped below, like any descriptor that ends up constant after binarizing).
        '''

        binary_descs = [desc for desc in Xy_data['X_train'] if Xy_data['X_train'][desc].dropna().nunique() == 2]
        if binary_descs:
            verify_results['onehot'] = verify_results['CV_score']
            verify_results['onehot_skipped'] = True
            verify_results['onehot_binary_descs'] = binary_descs
            return verify_results

        Xy_onehot = Xy_data.copy()
        constant_descs = []
        for desc in Xy_onehot['X_train']:
            desc_median = Xy_onehot['X_train'][desc].median()
            new_vals = [1 if val >= desc_median else 0 for val in Xy_onehot['X_train'][desc]]

            # a discrete descriptor with many ties at the median can still collapse to a
            # constant after the split - drop just that descriptor instead of letting it
            # invalidate the whole test
            if len(set(new_vals)) <= 1:
                constant_descs.append(desc)
                continue

            Xy_onehot['X_train_scaled'][desc] = new_vals

        if constant_descs:
            Xy_onehot['X_train_scaled'] = Xy_onehot['X_train_scaled'].drop(columns=constant_descs)
            if 'X_test_scaled' in Xy_onehot:
                Xy_onehot['X_test_scaled'] = Xy_onehot['X_test_scaled'].drop(columns=constant_descs)
            if 'X_external_scaled' in Xy_onehot:
                Xy_onehot['X_external_scaled'] = Xy_onehot['X_external_scaled'].drop(columns=constant_descs)

        if Xy_onehot['X_train_scaled'].shape[1] == 0:
            # every descriptor collapsed to a constant after binarization: nothing left to
            # evaluate, same rationale as the already-binary skip above
            verify_results['onehot'] = verify_results['CV_score']
            verify_results['onehot_skipped'] = True
            return verify_results

        Xy_onehot = load_n_predict(self, model_data, Xy_onehot, BO_opt=False)
        verify_results['onehot'] = Xy_onehot[f'{verify_results["error_type"]}_train']
        return verify_results


    def cluster_test(self,verify_results,Xy_data,model_data):
        '''
        Calculate the accuracy of a simple two-cluster-mean baseline (_ClusterMeanBaseline):
        clusters X into two groups with KMeans and predicts each point with its own cluster's
        training-y mean, evaluated out-of-fold via the same repeated_kfold_cv() used for the
        real model - so its RMSE is directly comparable to CV_score, unlike a naive in-sample
        baseline (which would almost always look artificially good on any small dataset,
        regardless of whether it is actually bimodal, and give a false positive here).

        A dataset where the points sit in two point clouds separated by a wide gap in y (i.e.
        barely any points cover the middle of the range) can make a model look deceptively good
        even if it has only learned "which of the two point clouds is this compound in" - not
        the underlying relationship. If the real model barely beats this trivial baseline, that
        can indicate that coarse grouping explains its apparent performance. However, a
        model with no predictive signal can also match this baseline on continuous random
        targets. This comparison alone is not evidence of two response groups and does not
        justify classification advice without inspecting the response distribution.

        _ClusterMeanBaseline predicts each point with its cluster's mean y - a continuous value
        that isn't a valid class label, so it can't be reused for classification as-is (an
        earlier version aliased this test to y_mean's result for classification, but that just
        duplicated a different, X-blind baseline - the majority-class test - under a misleading
        name, not a real equivalent). Skipped (N/A) for classification instead of guessing at a
        classification-specific baseline until one is actually designed and validated.
        '''

        if model_data['type'].lower() != 'reg':
            verify_results['cluster'] = verify_results['CV_score']
            verify_results['cluster_skipped'] = True
            return verify_results

        baseline_model = _ClusterMeanBaseline(random_state=model_data['seed'])
        Xy_cluster = repeated_kfold_cv(model_data, baseline_model, Xy_data.copy(), BO_opt=True)

        y_all_list,y_pred_all_list = [],[]
        for y_val,y_pred_vals in zip(Xy_cluster['y_train'], Xy_cluster['y_pred_train_all']):
            for y_pred_val in y_pred_vals:
                y_all_list.append(y_val)
                y_pred_all_list.append(y_pred_val)

        r2_cluster, mae_cluster, rmse_cluster = get_prediction_results(model_data, y_all_list, y_pred_all_list)
        verify_results['cluster'] = {'r2': r2_cluster, 'mae': mae_cluster, 'rmse': rmse_cluster}[verify_results['error_type']]

        return verify_results


    def mvl_baseline_test(self,verify_results,Xy_data,model_data):
        '''
        Compares the model with a plain linear baseline trained on the same descriptors with
        the same repeated CV (same folds/seed as CV_score): LinearRegression (ROBERT's MVL) for
        regression, LogisticRegression for classification. If the baseline does as well or
        better, a more complex algorithm isn't justified by the data.

        Not scored (unlike the flawed-model tests): this is a comparison of model complexity.
        Always evaluated on the same descriptors, folds and seed, including linear models
        and models previously screened by GENERATE.

        Sets verify_results['mvl'] (baseline CV score) and verify_results['mvl_status'] in
        'model_better' / 'similar' / 'baseline_better' / 'na' (+ 'mvl_na_reason')
        '''

        from sklearn.linear_model import LinearRegression, LogisticRegression

        verify_results['mvl'] = verify_results['CV_score']
        _,baseline_name = linear_baseline_code(model_data['type'])
        verify_results['mvl_name'] = baseline_name

        if model_data['type'].lower() == 'reg':
            baseline_model = LinearRegression()
        else:
            baseline_model = LogisticRegression(max_iter=1000, random_state=model_data['seed'])
        Xy_mvl = repeated_kfold_cv(model_data, baseline_model, Xy_data.copy(), BO_opt=True)

        y_all_list,y_pred_all_list = [],[]
        for y_val,y_pred_vals in zip(Xy_mvl['y_train'], Xy_mvl['y_pred_train_all']):
            for y_pred_val in y_pred_vals:
                y_all_list.append(y_val)
                y_pred_all_list.append(y_pred_val)
        metrics_mvl = get_prediction_results(model_data, y_all_list, y_pred_all_list)
        if model_data['type'].lower() == 'reg':
            metric_names = ['r2', 'mae', 'rmse']
        else:
            metric_names = ['acc', 'f1', 'mcc']
        mvl_score = dict(zip(metric_names, metrics_mvl))[verify_results['error_type']]
        verify_results['mvl'] = mvl_score

        # Keep the measured bar, but a model cannot be its own simpler alternative.
        # This presentation status never affects the three flawed-test penalties.
        if _is_baseline_model(model_data.get('model'), model_data['type']):
            verify_results['mvl_status'] = 'na'
            verify_results['mvl_na_reason'] = 'the evaluated model is the linear baseline itself'
            return verify_results

        # lower-is-better errors (MAE/RMSE) vs higher-is-better scores (R2/acc/F1/MCC)
        cv_score = verify_results['CV_score']
        if verify_results['error_type'].lower() in ['mae','rmse']:
            model_better = mvl_score >= (1+thres_mvl_baseline)*cv_score
            mvl_better = mvl_score <= (1-thres_mvl_baseline)*cv_score
        else:
            model_better = mvl_score <= cv_score - thres_mvl_baseline*abs(cv_score)
            mvl_better = mvl_score >= cv_score + thres_mvl_baseline*abs(cv_score)
        verify_results['mvl_status'] = 'model_better' if model_better else 'baseline_better' if mvl_better else 'similar'

        return verify_results


    def analyze_tests(self,verify_results):
        '''
        Function to check whether the tests pass and retrieve the corresponding colors:
        1. Blue for passing tests
        2. Red for failing tests
        '''

        blue_color = '#1f77b4'
        red_color = '#cd5c5c'
        yellow_color = '#c5c57d'
        gray_color = '#a9a9a9'
        colors = [None,None,None,None]
        results_print = [None,None,None,None]
        metrics = [None,None,None,None]

        # the threshold uses validation results to compare in the tests
        verify_results['higher_thres'] = (1+thres_test_pass)*verify_results['CV_score']
        verify_results['unclear_higher_thres'] = (1+thres_test_unclear)*verify_results['CV_score']
        # for higher-is-better metrics (r2/acc/mcc/f1, the only ones that use lower_thres/
        # unclear_lower_thres below), CV_score can be negative (e.g. a poor-fitting R2) - scaling
        # by (1-thres) then moves the threshold TOWARD zero, i.e. easier to pass, the opposite of
        # the intended "thres fraction worse than CV_score". Subtracting a fraction of
        # abs(CV_score) instead keeps the threshold on the "worse" side regardless of sign
        verify_results['lower_thres'] = verify_results['CV_score'] - thres_test_pass*abs(verify_results['CV_score'])
        verify_results['unclear_lower_thres'] = verify_results['CV_score'] - thres_test_unclear*abs(verify_results['CV_score'])

        # determine whether the tests pass
        test_names = ['y_mean','y_shuffle','onehot','cluster']
        for i,test_ver in enumerate(test_names):
            metrics[i] = verify_results[test_ver]

            # onehot test skipped (a descriptor is already binary, or every descriptor collapsed
            # to a constant - see onehot_test()): not scored, shown as N/A instead of being
            # forced through the pass/fail thresholds
            if test_ver == 'onehot' and verify_results.get('onehot_skipped',False):
                colors[i] = gray_color
                binary_descs = verify_results.get('onehot_binary_descs', [])
                if binary_descs:
                    shown = ', '.join(binary_descs[:3]) + (', ...' if len(binary_descs) > 3 else '')
                    results_print[i] = f'\n         - {test_ver}: N/A, descriptor(s) with only 2 values ({shown})'
                else:
                    results_print[i] = f'\n         - {test_ver}: N/A, all descriptors collapse to a constant when binarized'
                continue

            # cluster test skipped for classification (see cluster_test()): not scored
            if test_ver == 'cluster' and verify_results.get('cluster_skipped',False):
                colors[i] = gray_color
                results_print[i] = f'\n         - {test_ver}: N/A, not defined for classification'
                continue
            
            cv_score = verify_results['CV_score']
            if cv_score == 0:
                # A relative percentage is undefined when the reference score is zero.
                # Keep the threshold comparisons below (which remain well-defined) and
                # say why the percentage cannot be reported.
                error_difference = 'percentage difference unavailable (CV score is 0)'
                if verify_results['error_type'].lower() == 'mcc' and test_ver != 'y_mean':
                    error_difference += '; scoring penalty = -2 (zero CV MCC), regardless of the test result'
            else:
                if verify_results['error_type'].lower() in ['mae','rmse']:
                    relative_difference = (verify_results[test_ver]/cv_score - 1)*100
                else:
                    # For higher-is-better metrics (including negative MCC), normalize by
                    # |CV_score| so the sign still reflects whether the test score rose or fell.
                    relative_difference = ((verify_results[test_ver]-cv_score)/abs(cv_score))*100
                error_difference = f'{relative_difference:.2f}'.rstrip('0').rstrip('.') + '% difference'
            if verify_results['error_type'].lower() in ['mae','rmse']:
                if verify_results[test_ver] <= verify_results['unclear_higher_thres']:
                        colors[i] = red_color
                        results_print[i] = f'\n         x {test_ver}: FAILED, {verify_results["error_type"].upper()} = {verify_results[test_ver]:.2}, lower than threshold. {error_difference}.'
                elif verify_results[test_ver] <= verify_results['higher_thres']:
                        colors[i] = yellow_color
                        results_print[i] = f'\n         - {test_ver}: UNCLEAR, {verify_results["error_type"].upper()} = {verify_results[test_ver]:.2}, higher than original, but close to fail. {error_difference}.'
                else:
                        colors[i] = blue_color
                        results_print[i] = f'\n         o {test_ver}: PASSED, {verify_results["error_type"].upper()} = {verify_results[test_ver]:.2}, higher than thresholds. {error_difference}.'

            else:
                if verify_results[test_ver] >= verify_results['unclear_lower_thres']:
                        colors[i] = red_color
                        results_print[i] = f'\n         x {test_ver}: FAILED, {verify_results["error_type"].upper()} = {verify_results[test_ver]:.2}, higher than thresholds. {error_difference}.'
                elif verify_results[test_ver] >= verify_results['lower_thres']:
                        colors[i] = yellow_color
                        results_print[i] = f'\n         - {test_ver}: UNCLEAR, {verify_results["error_type"].upper()} = {verify_results[test_ver]:.2}, lower than original, but close to fail. {error_difference}.'
                else:
                        colors[i] = blue_color
                        results_print[i] = f'\n         o {test_ver}: PASSED, {verify_results["error_type"].upper()} = {verify_results[test_ver]:.2}, lower than thresholds. {error_difference}.'

        # Preserve the four diagnostic log rows for old readers. The first is
        # now an unscored baseline; only the remaining three are flawed tests.
        results_print[0] += ' Baseline comparison only (not scored).'
        if 'y_shuffle_sd' in verify_results:
            results_print[1] += f' Mean of 5 seeds; SD = {verify_results["y_shuffle_sd"]:.8g}.'
        constant_baseline = {
            'name': 'y-mean' if verify_results['error_type'] in ('rmse', 'mae', 'r2') else 'majority',
            'value': metrics[0], 'color': colors[0],
            'label': {'#1f77b4': 'pass', '#cd5c5c': 'fail',
                      '#c5c57d': 'unclear', '#a9a9a9': 'N/A'}[colors[0]],
        }
        test_names = ['Model'] + test_names[1:]
        colors = [blue_color] + colors[1:]
        metrics = [verify_results['CV_score']] + metrics[1:]

        # MVL baseline (not scored, see mvl_baseline_test()): own colour/label and log line.
        # The log line goes after the "Sorted CV" line (see print_verify()) so REPORT's parser
        # of the four diagnostic rows after the "Original ..." line is unaffected.
        mvl_status = verify_results.get('mvl_status','na')
        err = verify_results['error_type'].upper()
        # MVL (regression) or Logistic (classification), see linear_baseline_code()
        base_name = verify_results.get('mvl_name','MVL')
        # two-line bar labels so they fit above the last bar of the chart
        mvl_info = {'model_better': (blue_color, 'model\nbetter', 'o', 'the model is better than the linear baseline'),
                    'similar': (yellow_color, 'similar', '-', 'similar performance to the linear baseline'),
                    'baseline_better': (red_color, f'{base_name}\nbetter', 'x', 'the linear baseline is better than the model'),
                    'na': (gray_color, 'N/A', '-', None)}[mvl_status]
        if mvl_status == 'na':
            verify_results['mvl_print'] = f'\n         - {base_name} baseline (not scored): N/A, {verify_results.get("mvl_na_reason","")}'
        else:
            verify_results['mvl_print'] = (f'\n         {mvl_info[2]} {base_name} baseline (not scored): {mvl_status.upper()}, '
                                           f'{err} = {verify_results["mvl"]:.2} vs {verify_results["CV_score"]:.2} (model), {mvl_info[3]}.')

        linear_baseline = {'name': base_name, 'value': verify_results.get('mvl', float('nan')),
                           'color': mvl_info[0], 'label': mvl_info[1], 'band': thres_mvl_baseline}
        baselines = [constant_baseline, linear_baseline]
        if 'x_shuffle' in verify_results:
            value = verify_results['x_shuffle']
            if not np.isfinite(value):
                status, color = 'N/A', gray_color
            elif verify_results['error_type'].lower() in ('rmse', 'mae'):
                status, color = (('failed', red_color) if value <= verify_results['unclear_higher_thres'] else
                                 ('unclear', yellow_color) if value <= verify_results['higher_thres'] else
                                 ('passed', blue_color))
            else:
                status, color = (('failed', red_color) if value >= verify_results['unclear_lower_thres'] else
                                 ('unclear', yellow_color) if value >= verify_results['lower_thres'] else
                                 ('passed', blue_color))
            verify_results['x_shuffle_status'] = status
            sd = verify_results.get('x_shuffle_sd', 0.)
            baselines.insert(1, {'name': 'X-shuffle', 'value': value, 'color': color,
                                 'label': {'passed': 'pass', 'failed': 'fail'}.get(status, status), 'sd': sd})
            verify_results['x_shuffle_print'] = (
                f'\n         - X-shuffle baseline (not scored): {status.upper()}, '
                f'{err} = {value:.8g}, SD = {sd:.8g} (5 seeds).')
            controls = verify_results.get('randomization_controls', {})
            if 'x_shuffle' in controls:
                controls['x_shuffle']['status'] = status
        verify_metrics = {'test_names': test_names,
                          'colors': colors,
                          'metrics': metrics,
                          'higher_thres': verify_results['higher_thres'],
                          'lower_thres': verify_results['lower_thres'],
                          'unclear_higher_thres': verify_results['unclear_higher_thres'],
                          'unclear_lower_thres': verify_results['unclear_lower_thres'],
                          # Always drawn as a separate, unscored bar (see plot_metrics()).
                          'baseline': linear_baseline,
                          'baselines': baselines,
                          'distributions': ({'y_shuffle': {'sd': verify_results['y_shuffle_sd']}}
                                            if 'y_shuffle_sd' in verify_results else {}),
                          }

        return results_print,verify_results,verify_metrics


    def print_verify(self,results_print,verify_results,print_ver,model_data):
        '''
        Print and store the results of VERIFY
        '''

        validation_name = 'sorted cross-validation' if model_data['type'].lower() == 'reg' else 'leverage validation'
        print_ver += f'\n      Results of flawed models, unscored baselines and {validation_name}:'
        CV_type = f"{model_data['repeat_kfolds']}x {model_data['kfold']}-fold CV"
        # the printing order should be y-mean, y-shuffle, one-hot and cluster
        if verify_results['error_type'].lower() in ['mae','rmse']:
            print_ver += f'\n      Original {verify_results["error_type"].upper()} ({CV_type}) {verify_results["CV_score"]:.2} + {int(thres_test_unclear*100)}% & {int(thres_test_pass*100)}% threshold = {verify_results["unclear_higher_thres"]:.2} & {verify_results["higher_thres"]:.2}'
        else:
            print_ver += f'\n      Original {verify_results["error_type"].upper()} ({CV_type}) {verify_results["CV_score"]:.2} - {int(thres_test_unclear*100)}% & {int(thres_test_pass*100)}% threshold = {verify_results["unclear_lower_thres"]:.2} & {verify_results["lower_thres"]:.2}'
        print_ver += results_print[0]
        print_ver += results_print[1]
        print_ver += results_print[2]
        print_ver += results_print[3]
        if model_data['type'].lower() == 'reg':
            print_ver += f"\n         - Sorted {model_data['kfold']}-fold CV : R2 = {verify_results['r2_train_sorted_CV']}, MAE = {verify_results['mae_train_sorted_CV']}, RMSE = {verify_results['rmse_train_sorted_CV']}"
        elif model_data['type'].lower() == 'clas':
            plan = verify_results.get('classification_validation')
            if plan is not None:
                if plan['status'] == 'available':
                    print_ver += (f"\n         - Leverage validation : Accuracy = {verify_results['acc_leverage']:.4g}, "
                                  f"F1 score = {verify_results['f1_leverage']:.4g}, MCC = {verify_results['mcc_leverage']:.4g}; "
                                  f"{len(plan['holdout_positions'])}/{plan['pool_size']} training-pool rows held out")
                    if plan['class_coverage_adjusted']:
                        print_ver += '; global tail adjusted for class coverage'
                else:
                    print_ver += f"\n         - Leverage validation unavailable: {plan['reason']} Ordinary CV only."
                if verify_results.get('leverage_reconstructed'):
                    print_ver += '\n           Diagnostic reconstructed from saved descriptors; the original optimization is unchanged.'
            else:
                # Preserve the legacy log formatter for callers supplying older results.
                print_ver += f"\n         - Sorted CV : Accuracy = {verify_results['acc_train_sorted_CV']}, F1 score = {verify_results['f1_train_sorted_CV']}, MCC = {verify_results['mcc_train_sorted_CV']}"
        # Keep after validation: REPORT reads the four diagnostic rows by position.
        print_ver += verify_results.get('mvl_print','')
        print_ver += verify_results.get('x_shuffle_print', '')
        if 'randomization_controls' in verify_results:
            print_ver += '\n      - ' + RANDOMIZATION_LOG_PREFIX + json.dumps(
                verify_results['randomization_controls'], allow_nan=False, separators=(',', ':'))

        self.args.log.write(print_ver)
