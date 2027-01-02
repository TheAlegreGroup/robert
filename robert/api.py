"""Python estimator API: discover a ROBERT model, then predict with fitted state."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import warnings
from contextlib import contextmanager
from numbers import Integral, Real
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import r2_score
from robert._internal._cv import make_cv, validate_cv
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import ClassifierTags, RegressorTags
from sklearn.utils.validation import check_is_fitted

from robert._internal._api_preprocessing import DescriptorSelector, validate_frame
from robert._internal.argument_parser import set_options, var_dict
from robert.curate import curate
from robert.generate import generate
from robert.predict import predict as predict_module
from robert._internal.reproducibility import reproducible
from robert._internal._output import protected_workflow
from robert._internal._api_execution import run_discovery as _run_discovery
from robert.utils import _apply_full_refit_split_conformal, load_model, load_params
from robert.verify import verify


_NAME_COL = '__robert_name__'
_DEFAULT_Y = '__robert_y__'
_RESERVED_OPTIONS = {
    'varfile', 'command_line', 'extra_cmd', 'curate', 'generate', 'predict',
    'verify', 'aqme', 'report', 'cheers', 'checkml', 'destination', 'csv_name',
    'csv_test', 'y', 'names', 'params_dir', 'eval_model', 'model_obj',
    'model_file', 'model_params', '_api_predict', '_api_retain',
}


def _filter_robert_kwargs(kwargs):
    unknown = set(kwargs) - set(var_dict)
    if unknown:
        raise ValueError(f'Unknown ROBERT option(s): {sorted(unknown)}. Check the option names.')
    reserved = set(kwargs) & _RESERVED_OPTIONS
    if reserved:
        raise ValueError(
            f'RobertModel manages these options internally: {sorted(reserved)}. '
            'Pass data to fit/predict, and use workdir for output files.'
        )
    return dict(kwargs)


@contextmanager
def _chdir(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


@contextmanager
def _noninteractive_mpl():
    """Use Agg during the workflow and restore the caller's plotting state."""
    previous = matplotlib.get_backend()
    interactive = matplotlib.is_interactive()
    matplotlib.use('Agg', force=True)
    plt.ioff()
    try:
        yield
    finally:
        matplotlib.use(previous, force=True)
        plt.interactive(interactive)


class _ParamsAdapter:
    def __init__(self, seed, type_):
        self.args = set_options({'seed': seed, 'type': type_})
        self.args.log = SimpleNamespace(write=lambda message: warnings.warn(message, UserWarning))


def _find_params_csv(folder):
    if not folder.is_dir():
        raise FileNotFoundError(str(folder))
    paths = sorted(path for path in folder.glob('*.csv') if not path.name.endswith('_db.csv'))
    if len(paths) != 1:
        raise RuntimeError(f'Expected exactly one parameter CSV in {folder}, found {[p.name for p in paths]}.')
    return paths[0]


class RobertModel(BaseEstimator):
    """Run ROBERT model discovery and predict from the original input columns.

    :param problem_type: ``'reg'`` or ``'clas'`` (default ``'reg'``).
        ``auto_type`` can detect a binary target; ``problem_type_`` records the fitted task.
    :param filter_mode: ``'pfi'`` or ``'no_pfi'`` (default ``'pfi'``).
        Select the PFI-filtered or unfiltered winning model.
    :param workdir: Output folder, or None for managed temporary output.
        ROBERT module folders are replaced on fit; ``cleanup`` removes managed output.
    :param names: Optional identifier column in a DataFrame, treated as metadata.
        Identifiers and indices may repeat; predictions preserve row order.
    :param checkml: Run the final CheckML stage during fit (default True),
        generating PDF and Word methods reports. Requires full output mode
        and pip-installed PDF dependencies. The CheckML object is available in
        ``checkml_`` and its result mapping in ``checkml_results_``.
    :param seed: Integer random seed, or None for ROBERT's default.
    :param y_column: Target column extracted by ``fit(table)`` without a separate y.
    :param kwargs: ROBERT modeling options such as ``model``, ``kfold``, ``n_iter``,
        ``ignore``, ``discard``, ``categorical``, ``ml_workers`` (default 4, capped
        to usable CPUs and the administrator's worker limit), and
        ``output_mode`` (``'full'`` or ``'scores'``). Use ``checkml=False`` with
        scores mode to skip figures and PDF/Word reports. Scores mode retains
        numerical evaluation in ``evaluation_results_`` and accepts
        ``explanations=False`` to mark SHAP/PFI relevance as unassessed.
        Unknown options raise ValueError.

    ``fit`` runs CURATE, GENERATE, VERIFY, PREDICT and, by default, CheckML.
    ``predict`` reuses fitted preprocessing and the estimator in memory,
    without writing new plots or CSVs.
    The CLI's splitting, curation and scaling protocols are unchanged.
    """

    def __init__(self, problem_type='reg', filter_mode='pfi', workdir=None,
                 names=None, checkml=True, seed=None, y_column=None, **kwargs):
        if 'report' in kwargs:
            raise ValueError("The 'report' API option was renamed to 'checkml'; use checkml=True or checkml=False.")
        if 'type' in kwargs:
            warnings.warn("Passing 'type' is deprecated; use 'problem_type'.", DeprecationWarning, stacklevel=2)
            if problem_type != 'reg':
                raise ValueError("Pass only one of 'problem_type' or deprecated 'type'.")
            problem_type = kwargs.pop('type')
        if 'filter' in kwargs:
            warnings.warn("Passing 'filter' is deprecated; use 'filter_mode'.", DeprecationWarning, stacklevel=2)
            if filter_mode != 'pfi':
                raise ValueError("Pass only one of 'filter_mode' or deprecated 'filter'.")
            filter_mode = kwargs.pop('filter')
        self.problem_type = problem_type
        self.filter_mode = filter_mode
        self._user_names_col = names
        self.checkml = checkml
        self.y_column_init = y_column
        self._workdir_raw = workdir
        self._seed_explicit = seed
        self._rob_kwargs = _filter_robert_kwargs(kwargs)
        self._validate_options()
        self.workdir_ = Path(workdir).resolve() if workdir is not None else None
        self._tempdir_obj = None
        self.is_fitted_ = False

    def _validate_options(self):
        if self.problem_type not in ('reg', 'clas'):
            raise ValueError("problem_type must be 'reg' or 'clas'.")
        from robert._internal._parallel import validate_workers
        from robert._internal._presentation import validate_presentation
        validate_workers(self._rob_kwargs.get('ml_workers', var_dict['ml_workers']))
        validate_presentation(set_options(self._rob_kwargs))
        if not isinstance(self.checkml, bool):
            raise TypeError('checkml must be True or False.')
        if self.checkml and self._rob_kwargs.get('output_mode') == 'scores':
            raise ValueError("checkml=True requires output_mode='full'; scores mode produces structured results without PDF/Word reports.")
        if self.filter_mode not in ('pfi', 'no_pfi'):
            raise ValueError("filter_mode must be 'pfi' or 'no_pfi'.")
        if self._seed_explicit is not None and (
                isinstance(self._seed_explicit, bool) or not isinstance(self._seed_explicit, Integral)
                or not 0 <= self._seed_explicit < 2**32):
            raise ValueError('seed must be an integer between 0 and 2**32 - 1, or None.')
        for label, value in (('names', self._user_names_col), ('y_column', self.y_column_init)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'{label} must be a nonempty column name or None.')
        for name, minimum in (('kfold', 2), ('repeat_kfolds', 1), ('pfi_epochs', 1),
                              ('init_points', 0), ('n_iter', 0)):
            value = self._rob_kwargs.get(name, var_dict[name])
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}.')
        for name in ('conformal_coverage', 'conformal_calib_frac'):
            value = self._rob_kwargs.get(name, var_dict[name])
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < 1:
                raise ValueError(f'{name} must be a number strictly between 0 and 1.')
        for name in ('ignore', 'discard'):
            value = self._rob_kwargs.get(name, [])
            if not isinstance(value, list) or any(not isinstance(col, str) for col in value):
                raise ValueError(f'{name} must be a list of column names.')
        for name in ('auto_fill', 'auto_type', 'pfi_filter', 'corr_filter_x',
                     'corr_filter_y', 'rfecv_filter', 'conformal_enable', 'all_models', 'trust_artifacts'):
            if name in self._rob_kwargs and not isinstance(self._rob_kwargs[name], bool):
                raise TypeError(f'{name} must be True or False, not a string or number.')
        if self.filter_mode == 'pfi' and self._rob_kwargs.get('pfi_filter', True) is False:
            raise ValueError("filter_mode='pfi' requires pfi_filter=True; use filter_mode='no_pfi'.")

    def get_params(self, deep=True):
        """Return constructor options for sklearn cloning and parameter searches."""
        return dict(problem_type=self.problem_type, filter_mode=self.filter_mode,
                    workdir=self._workdir_raw, names=self._user_names_col,
                    checkml=self.checkml, seed=self._seed_explicit,
                    y_column=self.y_column_init, **self._rob_kwargs)

    def set_params(self, **params):
        """Validate new options and invalidate fitted state; call fit again afterward."""
        if params:
            options = self.get_params()
            options.update(params)
            replacement = type(self)(**options)
            self.cleanup()
            self.__dict__.clear()
            self.__dict__.update(replacement.__dict__)
        return self

    def __sklearn_is_fitted__(self):
        return self.is_fitted_

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        task = getattr(self, 'problem_type_', self.problem_type)
        tags.estimator_type = 'classifier' if task == 'clas' else 'regressor'
        tags.target_tags.required = True
        tags.classifier_tags = ClassifierTags() if task == 'clas' else None
        tags.regressor_tags = RegressorTags() if task == 'reg' else None
        return tags

    def __getstate__(self):
        # Serialized estimators do not own a TemporaryDirectory cleanup callback.
        state = self.__dict__.copy()
        state['_tempdir_obj'] = None
        if self._workdir_raw is None:
            state['workdir_'] = None
        return state

    def __enter__(self):
        self._ensure_workdir()
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False

    def cleanup(self):
        """Remove managed temporary output; fitted predictions remain usable."""
        if self._tempdir_obj is not None:
            self._tempdir_obj.cleanup()
            self._tempdir_obj = None
            self.workdir_ = None

    def _ensure_workdir(self):
        if self.workdir_ is None:
            self._tempdir_obj = tempfile.TemporaryDirectory(prefix='robert_api_')
            self.workdir_ = Path(self._tempdir_obj.name).resolve()
        self.workdir_.mkdir(parents=True, exist_ok=True)
        return self.workdir_

    def _reset_fit(self):
        self.is_fitted_ = False
        for name in list(self.__dict__):
            if name.endswith('_') and name not in ('is_fitted_', 'workdir_'):
                del self.__dict__[name]

    def _coerce_xy(self, X, y, names):
        if isinstance(X, np.ndarray):
            if X.ndim != 2:
                raise ValueError('X must be 2-D, with rows as samples and columns as predictors.')
            frame = pd.DataFrame(X, columns=[f'x{i}' for i in range(X.shape[1])])
        elif isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            raise TypeError('X must be a pandas DataFrame or a 2-D numpy.ndarray.')
        validate_frame(frame)
        names_col = names if names is not None else self._user_names_col
        if names_col is not None and names_col not in frame:
            raise ValueError(f'names column {names_col!r} not found in X.')
        if y is None:
            key = self.y_column_init
            if key is None or key not in frame:
                raise ValueError('Pass y separately, or set y_column to a target column in X.')
            if key == names_col:
                raise ValueError('The target column cannot also be the names column.')
            series = frame.pop(key)
        else:
            if isinstance(y, pd.Series) and not y.index.equals(frame.index):
                raise ValueError('X and y indexes must match in the same order. Align y with X before fitting.')
            values = np.asarray(y)
            if values.ndim != 1 or len(values) != len(frame):
                raise ValueError('y must be a 1-D target with exactly one value per row of X.')
            key = str(y.name) if isinstance(y, pd.Series) and y.name is not None else self.y_column_init or _DEFAULT_Y
            series = pd.Series(values, index=frame.index, name=key)
        if not str(series.name).strip():
            series.name = _DEFAULT_Y
        if str(series.name).casefold() in frame.columns.str.casefold():
            raise ValueError(
                f'Target name {series.name!r} also occurs in X. Remove the target column '
                'from X, rename y, or use fit(table) with y_column.'
            )
        if series.isna().any():
            raise ValueError('y contains missing target values; provide a target for every training row.')
        if pd.api.types.is_complex_dtype(series):
            raise ValueError('Complex targets are not supported.')
        numeric_target = pd.to_numeric(series, errors='coerce')
        if numeric_target.notna().all():
            if not np.isfinite(numeric_target.to_numpy(dtype=float)).all():
                raise ValueError('y must contain finite values.')
        elif self.problem_type == 'reg' and not (
                self._rob_kwargs.get('auto_type', True) and series.nunique() == 2):
            raise ValueError("Regression targets must be numeric; use problem_type='clas' for class labels.")
        if names_col is None:
            names_col = _NAME_COL
            while names_col.casefold() in frame.columns.str.casefold() or names_col.casefold() == str(series.name).casefold():
                names_col += '_'
            frame.insert(0, names_col, [f'row-{i:08}' for i in range(len(frame))])
        return frame, series, names_col

    def _build_train_frame(self, X_df, y_series):
        if str(y_series.name).casefold() in X_df.columns.str.casefold():
            raise ValueError(f'Target name {y_series.name!r} would overwrite a predictor.')
        output = X_df.copy()
        output[y_series.name] = y_series.to_numpy()
        return output

    @reproducible
    @protected_workflow
    def fit(self, X, y=None, names=None, **fit_params):
        """Discover a model and retain its fitted prediction state.

        X is a DataFrame or 2-D array; y is a 1-D target. A target Series must
        have the same index as X. Unknown fit arguments raise TypeError, even
        when None. Nonempty sample weights are unsupported; sample_weight=None
        is accepted as an explicit sklearn routing no-op. Discovery runs in a
        child process and never changes the caller's working directory.
        """
        self._validate_options()
        # sample_weight=None is sklearn metadata routing's explicit no-op. Unknown
        # names are errors even with None; nonempty weights remain unsupported.
        unsupported = [key for key, value in fit_params.items() if key != 'sample_weight' or value is not None]
        if unsupported:
            raise TypeError(f'Unsupported fit argument(s): {unsupported}. Sample weights are not supported.')
        if names is not None and (not isinstance(names, str) or not names.strip()):
            raise ValueError('names must be a nonempty column name or None.')
        frame, target, names_col = self._coerce_xy(X, y, names)
        original_columns = list(frame.columns)
        if names is None and self._user_names_col is None:
            original_columns.remove(names_col)
        excluded = set(self._rob_kwargs.get('ignore', []) + self._rob_kwargs.get('discard', []))
        missing = excluded - set(frame.columns)
        if missing:
            raise ValueError(f'Ignored/discarded columns not found in X: {sorted(missing)}.')
        predictors = [col for col in frame if col != names_col and col not in excluded]
        if not predictors:
            raise ValueError('X contains no predictor columns after ignoring metadata.')
        self._reset_fit()
        train_frame = self._build_train_frame(frame, target)
        workdir = self._ensure_workdir()
        source_path = getattr(self, '_csv_source_path', None)
        train_path = Path(source_path) if source_path is not None else workdir / '_robert_train.csv'
        if source_path is None:
            train_frame.to_csv(train_path, index=False)
        base = copy.deepcopy(self._rob_kwargs)
        base.update(command_line=False, csv_test='', type=self.problem_type)
        external = getattr(self, '_csv_external_frame', None)
        if external is not None:
            external = external.copy()
            original_test = getattr(self, '_csv_external_path', None)
            if names_col in external and original_test is not None:
                test_path = Path(original_test)
            else:
                if names_col not in external:
                    external.insert(0, names_col, [f'row-{i:08}' for i in range(len(external))])
                test_path = workdir / '_robert_test.csv'
                external.to_csv(test_path, index=False)
            base['csv_test'] = str(test_path)
        if self._seed_explicit is not None:
            base['seed'] = int(self._seed_explicit)
        try:
            result = _run_discovery(workdir=workdir, train_path=train_path, target=str(target.name),
                                    names=names_col, options=base, checkml=self.checkml)
            if self.checkml:
                self.checkml_results_ = result['checkml_results']
            if result.get('checkml_results') is not None:
                self.evaluation_results_ = result['checkml_results']
            encoder = result['encoder']
            self._retain_fitted_model(workdir, encoder, result.get('retained_models', {}))
            self._fit_cv_models()
            if self.checkml:
                from checkml import checkml as CheckML
                self.checkml_ = CheckML.from_results(
                    self.checkml_results_, model_name=getattr(self, 'model_data_', {}).get('model'),
                    variant='PFI' if self.filter_mode_ == 'pfi' else 'No PFI', workdir=workdir)
        except SystemExit as error:
            self._reset_fit()
            raise RuntimeError(f'ROBERT stopped before fit completed. See the module logs in {workdir}.') from error
        except Exception:
            self._reset_fit()
            raise
        self.input_columns_ = original_columns
        self.input_features_ = list(encoder.feature_names_in_)
        self.n_features_in_ = len(original_columns)
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(original_columns, dtype=object)
        self.names_col_ = names_col
        self.is_fitted_ = True
        return self

    def _retain_fitted_model(self, workdir, encoder, retained_models=None):
        self.filter_mode_ = self.filter_mode
        subdir = 'PFI' if self.filter_mode_ == 'pfi' else 'No_PFI'
        folder = workdir / 'GENERATE/Best_model' / subdir
        if self.filter_mode_ == 'pfi' and not any(
                not path.stem.endswith('_db') for path in folder.glob('*.csv')):
            audits = list((workdir / 'GENERATE/Raw_data/PFI').glob('*_pfi_selection.json'))
            if audits and all(json.loads(path.read_text(encoding='utf-8')).get('status') ==
                              'reduction_unavailable' for path in audits):
                self.filter_mode_ = 'no_pfi'
                subdir = 'No_PFI'
                warnings.warn('PFI reduction unavailable; using the No PFI model.', UserWarning)
        path = _find_params_csv(workdir / 'GENERATE/Best_model' / subdir)
        adapter = _ParamsAdapter(self._seed_explicit if self._seed_explicit is not None else var_dict['seed'], self.problem_type)
        model_data = load_params(adapter, str(path))
        self.problem_type_ = model_data['type'].lower()
        adapter.args.type = self.problem_type_
        self.model_data_ = model_data
        self.y_col_ = str(model_data['y'])
        self.X_columns_ = list(model_data['X_descriptors'])
        self.selected_features_ = np.asarray(self.X_columns_, dtype=object)
        db = pd.read_csv(path.with_name(path.stem + '_db.csv'))
        db = db.sort_values(model_data['names'], kind='stable').reset_index(drop=True)
        selected = db[self.X_columns_]
        training = db['Set'].ne('Test')
        # Match GENERATE/VERIFY/PREDICT's CV-pool-fitted transformation.
        scaler = StandardScaler().fit(selected.loc[training])
        self._training_X_ = scaler.transform(selected)[training]
        self._training_y_ = db.loc[training, self.y_col_].to_numpy()
        # Fit selection against retained rows only. Removed rows may contain
        # categories absent from CURATE's fitted mapping.
        selector = DescriptorSelector(tuple(self.X_columns_)).fit(selected)
        self.preprocessor_ = Pipeline([('encode', encoder), ('select', selector), ('scale', scaler)])
        from robert._internal._evaluation import fitted_id
        retained = (retained_models or {}).get(fitted_id(model_data, self._training_X_, self._training_y_))
        if retained is None:
            self.estimator_ = load_model(adapter, model_data['model'], **copy.deepcopy(model_data['params']))
            self.estimator_.fit(self._training_X_, self._training_y_)
            self._cv_models_ = None
        else:
            self.estimator_ = retained['estimator']
            self._cv_models_ = retained.get('models')
            self._oof_predictions_ = retained['oof']
        self._conformal_half_width_ = None
        self._conformal_unavailable_reason_ = None
        self.conformal_calibration_method_ = None
        if self.problem_type_ == 'clas':
            mapping = model_data.get('class_mapping_reverse') or {}
            self._class_mapping_ = mapping
            self.classes_ = np.asarray([mapping.get(int(code), code) for code in self.estimator_.classes_])

    def _prediction_frame(self, X):
        if isinstance(X, np.ndarray):
            if X.ndim != 2 or X.shape[1] != self.n_features_in_:
                raise ValueError(f'X must be 2-D with the original {self.n_features_in_} input columns in training order.')
            frame = pd.DataFrame(X, columns=self.input_columns_)
        elif isinstance(X, pd.DataFrame):
            frame = X
        else:
            raise TypeError('X must be a pandas DataFrame or a 2-D numpy.ndarray.')
        validate_frame(frame)
        missing = [col for col in self.input_features_ if col not in frame]
        if missing:
            raise ValueError(f'Missing predictor columns: {missing}. Pass the original raw training predictors.')
        return frame

    def _fit_cv_models(self):
        if self._cv_models_ is not None:
            return
        data = self.model_data_
        models = []
        repeats, folds = int(data['repeat_kfolds']), int(data['kfold'])
        validate_cv(self._training_y_, self.problem_type_, folds, repeats, context='API training pool')
        oof = np.empty((len(self._training_y_), repeats))
        for repeat in range(repeats):
            cv = make_cv(self._training_y_, self.problem_type_, folds,
                         repeats=None, random_state=repeat, context='API training pool')
            for train, valid in cv.split(self._training_X_, self._training_y_):
                model = clone(self.estimator_)
                try:
                    model.fit(self._training_X_[train], self._training_y_[train])
                except ValueError as error:
                    if self.problem_type_ != 'clas' or 'worse than random' not in str(error).lower():
                        raise
                    model = DummyClassifier(strategy='most_frequent').fit(
                        self._training_X_[train], self._training_y_[train])
                oof[valid, repeat] = model.predict(self._training_X_[valid])
                models.append(model)
        self._cv_models_ = models
        self._oof_predictions_ = oof

    def _conformal_width(self):
        if not self._rob_kwargs.get('conformal_enable', True):
            raise ValueError('Conformal intervals are disabled; enable conformal_enable and fit again.')
        if self._conformal_half_width_ is None:
            self._fit_cv_models()
            adapter = _ParamsAdapter(int(self.model_data_['seed']), self.problem_type_)
            for key in ('conformal_enable', 'conformal_coverage', 'conformal_calib_frac'):
                setattr(adapter.args, key, self._rob_kwargs.get(key, var_dict[key]))
            data = {'X_train_scaled': self._training_X_, 'y_train': self._training_y_}
            result = _apply_full_refit_split_conformal(
                adapter, self.model_data_, data, self.estimator_,
                y_cv_mean_train=self._oof_predictions_.mean(axis=1))
            self._conformal_half_width_ = float(result['full_refit_conformal_half_width'])
            self.conformal_calibration_method_ = result['full_refit_conformal_method']
            self._conformal_unavailable_reason_ = result['full_refit_conformal_reason']
        if not np.isfinite(self._conformal_half_width_):
            raise RuntimeError('No finite conformal interval is available for this training set. '
                               + (self._conformal_unavailable_reason_ or ''))
        return self._conformal_half_width_

    @reproducible
    def predict(self, X, return_std=False, return_uncertainty=False, prediction_mode='cv'):
        """Predict raw rows in input order, optionally returning uncertainty arrays.

        return_std=True or return_uncertainty='cv_sd' returns (y, sd).
        Regression supports 'conformal' for (y, half_width) and 'both' for
        (y, sd, half_width). CV SD measures refit disagreement; conformal coverage
        is approximate. Default CV averaging/voting matches ROBERT PREDICT;
        prediction_mode='full_refit' explicitly selects the full-pool estimator.
        """
        check_is_fitted(self, msg='Call fit before predict.')
        if not isinstance(return_std, bool):
            raise TypeError('return_std must be True or False.')
        if return_uncertainty is not False and (
                not isinstance(return_uncertainty, str) or return_uncertainty not in ('cv_sd', 'conformal', 'both')):
            raise ValueError("return_uncertainty must be False, 'cv_sd', 'conformal', or 'both'.")
        mode = return_uncertainty if return_uncertainty is not False else 'cv_sd' if return_std else False
        if return_std and return_uncertainty is not False:
            warnings.warn('return_uncertainty is set; return_std is ignored.', UserWarning, stacklevel=2)
        if mode in ('conformal', 'both') and self.problem_type_ != 'reg':
            raise ValueError("return_uncertainty='conformal' is only supported for problem_type='reg'.")
        if prediction_mode not in ('cv', 'full_refit'):
            raise ValueError("prediction_mode must be 'cv' or 'full_refit'.")
        transformed = self.preprocessor_.transform(self._prediction_frame(X))
        if prediction_mode == 'full_refit':
            prediction = self.estimator_.predict(transformed)
        else:
            raw = np.asarray([model.predict(transformed) for model in self._cv_models_])
            if self.problem_type_ == 'reg':
                prediction = raw.mean(axis=0)
            else:
                # Match ROBERT's majority vote and deterministic tie-breaking.
                prediction = np.asarray([np.unique(values, return_counts=True)[0][
                    np.argmax(np.unique(values, return_counts=True)[1])] for values in raw.T])
        if self.problem_type_ == 'clas' and self._class_mapping_:
            prediction = np.asarray([self._class_mapping_[int(code)] for code in prediction])
        if mode is False:
            return prediction
        if mode in ('cv_sd', 'both'):
            self._fit_cv_models()
            sd = np.std([model.predict(transformed) for model in self._cv_models_], axis=0)
        if mode in ('conformal', 'both'):
            half_width = np.full(len(prediction), self._conformal_width())
        if mode == 'cv_sd':
            return prediction, sd
        if mode == 'conformal':
            return prediction, half_width
        return prediction, sd, half_width

    def best_model_info(self):
        """Return a copy of the selected model, parameters, descriptors and task."""
        check_is_fitted(self, msg='Call fit before best_model_info.')
        return copy.deepcopy(dict(model=self.model_data_['model'], params=self.model_data_['params'],
                                  descriptors=self.X_columns_, filter_mode=self.filter_mode_,
                                  y=self.y_col_, problem_type=self.problem_type_))

    def score(self, X, y):
        """Return R² for regression or exact-label accuracy for classification."""
        values = np.asarray(y)
        if values.ndim != 1 or len(values) != len(X):
            raise ValueError('y must have one target value per prediction row.')
        if isinstance(X, pd.DataFrame) and isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError('X and y indexes must match in the same order.')
        predicted = self.predict(X)
        if self.problem_type_ == 'reg':
            return float(r2_score(values, predicted))
        if pd.isna(values).any():
            raise ValueError('y contains missing class labels.')
        return float(np.mean(values == predicted))



def _csv_table(csv_path, *, names=None, target=None):
    """Read a user table with the CLI delimiter rules and unchanged identifiers."""
    from robert._internal._csv import read_csv, csv_header
    if not isinstance(csv_path, (str, os.PathLike)) or not str(csv_path).strip():
        raise TypeError('Provide a CSV filesystem path, not an X matrix or y array.')
    path = Path(csv_path).expanduser().resolve(strict=True)
    header = csv_header(path)
    normalized = [column.casefold() for column in header]
    if len(set(normalized)) != len(normalized):
        raise ValueError('CSV column names must be unique, including capitalization.')
    frame = read_csv(path)
    validate_frame(frame)
    for role, column in (('names', names), ('y', target)):
        if column is not None:
            if not isinstance(column, str) or not column.strip():
                raise ValueError(f'{role} must be a nonempty CSV column name.')
            if column not in frame:
                raise ValueError(f'{role} column {column!r} not found in {path.name}.')
    if names is not None and names == target:
        raise ValueError('The target column cannot also be the names column.')
    if names is not None:
        frame[names] = read_csv(path, usecols=[names], dtype=str, keep_default_na=False)[names]
    return path, frame


class RobertRun(RobertModel):
    """CSV-first workflow returned by :func:`robert`.

    ``csv_name`` identifies training/evaluation data; ``csv_test`` identifies
    new prediction data. Name and target columns are selected by their labels.
    """

    def fit(self, csv_name, *, names=None, y=None, csv_test=None):
        """Run discovery using one CSV, with an optional external prediction CSV."""
        name_column = names if names is not None else self._user_names_col
        target_column = y if y is not None else self.y_column_init
        if not isinstance(target_column, str) or not target_column.strip():
            raise ValueError('Set y to the target column name in csv_name.')
        path, frame = _csv_table(csv_name, names=name_column, target=target_column)
        external_path, external = (None, None)
        if csv_test is not None:
            external_path, external = _csv_table(csv_test)
            # Preserve optional IDs with leading zeros/literal NA values.
            if name_column is not None and name_column in external:
                external_path, external = _csv_table(csv_test, names=name_column)
        target = frame.pop(target_column)
        self._csv_source_path = path if name_column is not None else None
        self._csv_external_path = external_path
        self._csv_external_frame = external
        try:
            super().fit(frame, target, names=name_column)
        finally:
            self._csv_source_path = None
            self._csv_external_path = None
            self._csv_external_frame = None
        self.csv_name_ = path
        self.csv_test_ = external_path
        self.n_features_in_ = len(self.input_features_)
        self.feature_names_in_ = np.asarray(self.input_features_, dtype=object)
        return self

    def predict(self, csv_test, *, names=None, return_std=False,
                return_uncertainty=False, prediction_mode='cv'):
        """Predict rows from csv_test in file order using the fitted model."""
        check_is_fitted(self, msg='Run robert(csv_name=..., names=..., y=...) first.')
        _, frame = _csv_table(csv_test, names=names)
        return super().predict(frame, return_std=return_std,
                               return_uncertainty=return_uncertainty, prediction_mode=prediction_mode)

    def score(self, csv_test, *, y=None, names=None):
        """Score a labelled prediction CSV using its target column."""
        check_is_fitted(self)
        _, frame = _csv_table(csv_test, names=names, target=y or self.y_col_)
        values = frame[y or self.y_col_].to_numpy()
        predicted = self.predict(csv_test=csv_test, names=names)
        if self.problem_type_ == 'reg':
            return float(r2_score(values, predicted))
        if pd.isna(values).any():
            raise ValueError('The target column contains missing class labels.')
        return float(np.mean(values == predicted))


def robert(csv_name, *, names=None, y=None, csv_test=None, workdir=None, **options):
    """Run ROBERT from a CSV and return fitted predictions and a CheckML object.

    Examples::

        run = robert(csv_name='training.csv', names='Name', y='Target')
        predictions = run.predict(csv_test='new_data.csv')
        print(run.checkml_.score_interpolation)

    Other ROBERT options are supplied in the same call. Output is written to
    workdir (the current directory by default), matching terminal workflows.
    """
    if 'destination' in options:
        if workdir is not None:
            raise ValueError('Pass only one of workdir or destination.')
        workdir = options.pop('destination')
    if 'type' in options:
        if 'problem_type' in options:
            raise ValueError('Pass only one of type or problem_type.')
        options['problem_type'] = options.pop('type')
    if 'y_column' in options:
        raise ValueError('Use y to select the target column in csv_name.')
    if 'model' in options and isinstance(options['model'], str):
        from robert.utils import format_lists
        options['model'] = format_lists(options['model'])
    run = RobertRun(names=names, y_column=y,
                    workdir=Path.cwd() if workdir is None else workdir, **options)
    return run.fit(csv_name=csv_name, names=names, y=y, csv_test=csv_test)
