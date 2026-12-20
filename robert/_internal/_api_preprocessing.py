"""Fitted input transformations shared by CURATE, PREDICT and the Python API."""

import numpy as np
import pandas as pd
from collections import Counter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.utils.validation import check_is_fitted


def validate_frame(frame):
    """CSV-backed training requires unambiguous, nonempty string column names."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('X must be a pandas DataFrame or a 2-D numpy.ndarray.')
    if not len(frame) or not len(frame.columns):
        raise ValueError('X must contain at least one row and one column.')
    if any(not isinstance(col, str) or not col.strip() for col in frame.columns):
        raise ValueError('DataFrame column names must be nonempty strings.')
    if pd.Index(frame.columns.str.casefold()).duplicated().any():
        raise ValueError('X contains duplicate column names (including names differing only in case).')


class PredictionInputError(ValueError):
    """Invalid rows with their original positions; the batch is never shortened."""

    def __init__(self, failures):
        self.failures = pd.DataFrame(failures, columns=['row_position', 'index', 'column', 'reason'])
        self.row_positions = sorted(self.failures.row_position.unique().tolist())
        super().__init__('Prediction input contains invalid rows (positions start at 0):\n' +
                         self.failures.to_string(index=False))


class InputEncoder(TransformerMixin, BaseEstimator):
    """Learn numeric imputation and category mappings once, before ROBERT curation."""

    def __init__(self, categorical='onehot', auto_fill=True, allow_missing_categories=False,
                 reserved_names=(), handle_unknown='error'):
        self.categorical = categorical
        self.auto_fill = auto_fill
        self.allow_missing_categories = allow_missing_categories
        self.reserved_names = reserved_names
        self.handle_unknown = handle_unknown

    def _numeric(self, frame):
        if any(pd.api.types.is_complex_dtype(frame[col]) for col in self.numeric_columns_):
            raise ValueError('Complex predictors are not supported.')
        try:
            data = frame[self.numeric_columns_].to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as error:
            raise ValueError('Numeric predictor columns contain nonnumeric values.') from error
        if np.isinf(data).any() or np.iscomplexobj(data):
            raise ValueError('Numeric predictors must not contain infinity or complex values.')
        if not self.auto_fill and np.isnan(data).any():
            raise ValueError('Numeric predictors contain missing values; fill them or use auto_fill=True.')
        return data

    def _categories(self, frame, column):
        if not self.allow_missing_categories and frame[column].isna().any():
            raise ValueError(f'Categorical column {column!r} contains missing values; fill them first.')
        return frame.loc[frame[column].notna(), [column]].astype(str)

    def fit(self, X, y=None):
        validate_frame(X)
        if self.categorical not in ('onehot', 'numbers'):
            raise ValueError("categorical must be 'onehot' or 'numbers'.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        self.numeric_columns_ = [col for col in X if pd.api.types.is_numeric_dtype(X[col])]
        if any(pd.api.types.is_complex_dtype(X[col]) for col in self.numeric_columns_):
            raise ValueError('Complex predictors are not supported.')
        self.imputer_ = None
        if self.numeric_columns_:
            numeric = self._numeric(X)
            if self.auto_fill:
                self.imputer_ = KNNImputer(n_neighbors=5, keep_empty_features=True).fit(numeric)

        self.encoders_ = {}
        self.output_columns_ = {}
        occupied = {name.casefold() for name in self.numeric_columns_ + list(self.reserved_names)}
        # Preserve ROBERT's established bare category names when unambiguous.
        labels = Counter(str(value).casefold() for col in X if col not in self.numeric_columns_
                         for value in X[col].dropna().astype(str).unique())
        for column in X:
            if column in self.numeric_columns_:
                self.output_columns_[column] = [column]
                continue
            data = self._categories(X, column)
            encoder = (OneHotEncoder(sparse_output=False, handle_unknown=self.handle_unknown)
                       if self.categorical == 'onehot' else
                       OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
                       if self.handle_unknown == 'ignore' else OrdinalEncoder(handle_unknown='error'))
            encoder.fit(data)
            self.encoders_[column] = encoder
            candidates = ([str(value) if labels[str(value).casefold()] == 1
                           and str(value).casefold() not in occupied else f'{column}={value}'
                           for value in encoder.categories_[0]]
                          if self.categorical == 'onehot' else [column])
            names = []
            for candidate in candidates:
                name = candidate
                count = 1
                while name.casefold() in occupied:
                    name = f'{candidate}__{count}'
                    count += 1
                occupied.add(name.casefold())
                names.append(name)
            self.output_columns_[column] = names
        return self

    def transform(self, X):
        check_is_fitted(self, 'output_columns_')
        validate_frame(X)
        missing = [col for col in self.feature_names_in_ if col not in X]
        if missing:
            raise ValueError(f'Missing predictor columns: {missing!r}. Pass the original training columns.')
        failures = []
        for column in self.feature_names_in_:
            values = X[column]
            if column in self.numeric_columns_:
                converted = pd.to_numeric(values, errors='coerce')
                invalid = values.notna() & converted.isna()
                reason = 'Numeric predictor contains nonnumeric or infinite values; Complex values are unsupported'
                if pd.api.types.is_complex_dtype(converted):
                    invalid = pd.Series(True, index=X.index)
                else:
                    invalid |= np.isinf(converted.to_numpy(dtype=float, na_value=np.nan))
                if not self.auto_fill:
                    invalid |= values.isna()
                    reason += ' or missing values (auto_fill=False)'
            else:
                allowed = self.encoders_[column].categories_[0]
                invalid = (values.notna() & ~values.astype(str).isin(allowed)
                           if getattr(self, 'handle_unknown', 'error') == 'error' else pd.Series(False, index=X.index))
                if not self.allow_missing_categories:
                    invalid |= values.isna()
                reason = 'Cannot encode categorical predictor: unseen or unsupported missing category'
            for position in np.flatnonzero(invalid.to_numpy()):
                failures.append((int(position), X.index[position], column, reason))
        if failures:
            raise PredictionInputError(failures)
        core_columns = getattr(self, 'core_imputer_columns_', [])
        if (getattr(self, 'core_imputer_', None) is not None
                and set(core_columns).issubset(self.numeric_columns_)
                and X[self.numeric_columns_].isna().any().any()):
            X = X.copy()
            columns = self.core_imputer_columns_
            # Only descriptor columns participate in neighbor distances.
            numeric = X.reindex(columns=columns).to_numpy(dtype=float, na_value=np.nan)
            filled = self.core_imputer_.transform(numeric)
            for i, column in enumerate(columns):
                if column in X:
                    X[column] = filled[:, i]
        parts = {}
        if self.numeric_columns_:
            numeric = self._numeric(X)
            if self.imputer_ is not None:
                numeric = self.imputer_.transform(numeric)
            for i, column in enumerate(self.numeric_columns_):
                parts[column] = pd.DataFrame({column: numeric[:, i]}, index=X.index)
        for column, encoder in self.encoders_.items():
            try:
                present = X[column].notna().to_numpy()
                fill = 0. if self.categorical == 'onehot' else -1.
                values = np.full((len(X), len(self.output_columns_[column])), fill)
                categories = self._categories(X, column)
                if len(categories):
                    values[present] = encoder.transform(categories)
            except ValueError as error:
                raise ValueError(
                    f'Cannot encode categorical predictor {column!r}: {error}. '
                    'Use categories represented in the training data.'
                ) from error
            parts[column] = pd.DataFrame(values, columns=self.output_columns_[column], index=X.index)
        return pd.concat([parts[col] for col in self.feature_names_in_], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'output_columns_')
        return np.asarray([name for col in self.feature_names_in_ for name in self.output_columns_[col]], dtype=object)


class DescriptorSelector(TransformerMixin, BaseEstimator):
    """Keep the chosen encoded descriptors in the saved model's exact order."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        self.transform(X)
        return self

    def transform(self, X):
        return X.loc[:, list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)
