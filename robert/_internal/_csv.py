"""Read user CSV files without rewriting their contents."""

import csv

import pandas as pd


def csv_delimiter(path):
    """Detect common spreadsheet delimiters using CSV quoting rules."""
    with open(path, encoding='utf-8-sig', newline='') as stream:
        sample = stream.read(65536)
    for candidate in (sample, sample.splitlines()[0] if sample else ''):
        try:
            return csv.Sniffer().sniff(candidate, delimiters=',;\t').delimiter
        except csv.Error:
            pass
    return ','  # Also handles a single-column file.


def read_csv(path, **kwargs):
    """Parse comma, semicolon or tab files; accept decimal commas with semicolons.

    Decimal conversion is performed on complete numeric fields by pandas, never
    by substituting punctuation in CSV text. Quoted labels and multiline fields
    retain their contents. ROBERT-produced CSVs remain comma-delimited.
    """
    delimiter = csv_delimiter(path)
    frame = pd.read_csv(path, sep=delimiter, decimal=',' if delimiter == ';' else '.',
                        encoding='utf-8-sig', **kwargs)
    if delimiter == ';':
        # Semicolon spreadsheets can also use decimal points. pandas' comma
        # decimal parser leaves those columns as text; convert only whole numeric
        # columns, leaving labels such as "a,b" and "a;b" intact.
        for column in frame.select_dtypes(include=['object', 'string']):
            try:
                frame[column] = pd.to_numeric(frame[column], errors='raise')
            except (TypeError, ValueError):
                pass
    return frame


def csv_header(path):
    """Return the original field names, including any duplicates, quote aware."""
    with open(path, encoding='utf-8-sig', newline='') as stream:
        return next(csv.reader(stream, delimiter=csv_delimiter(path)))
