#!/usr/bin/env python

######################################################################.
######################################################################
###                                                                ###
###  ROBERT is a tool that allows to carry out automated:          ###
###  (CURATE) Curate the data                                      ###
###  (GENERATE) Optimize the ML model                              ###
###  (VERIFY) ML model analysis                                    ###
###  (PREDICT) Predict new data                                    ###
###  (AQME) AQME-ROBERT workflow                                   ###
###  (CHECKML) Evaluate models and report the results               ###
###  (CHEERS) Acknowledgements                                     ###
###                                                                ###
######################################################################
###                                                                ###
###  Authors: Juan V. Alegre Requena, David Dalmau Ginesta         ###
###                                                                ###
###  Please, report any bugs or suggestions to:                    ###
###  jv.alegre@csic.es                                             ###
###                                                                ###
######################################################################
######################################################################.


import os
import sys
from robert._internal._errors import RobertError
import shutil
from pathlib import Path
from robert._internal._csv import read_csv
from robert.curate import curate
from robert.generate import generate
from robert.verify import verify
from robert.predict import predict
from robert.aqme import aqme
from robert._internal.reproducibility import reproducible
from robert._internal._output import preserve_outputs
from robert.utils import (command_line_args,missing_inputs)


@reproducible
def main(exe_type='command',sys_args=None):
    """
    Main function of ROBERT, acts as the starting point when the program is run through a terminal
    """

    # ensure console output can print non-ASCII characters (e.g. Greek letters in descriptor
    # names, such as mu in Sterimol-derived columns) - Windows terminals often report a legacy
    # codepage (e.g. cp1252) as sys.stdout's encoding even when the terminal itself renders
    # UTF-8 fine, which crashes print() with UnicodeEncodeError on unsupported characters
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            try:
                stream.reconfigure(encoding='utf-8', errors='replace')
            except Exception:
                pass

    # load user-defined arguments from command line
    args = command_line_args(exe_type,sys_args)
    args.command_line = True

    with preserve_outputs():
        return _run_workflow(args)


def _run_workflow(args):
    # --report remains an alias for reporting existing workflow results.
    # New workflows select the CheckML stage with --checkml.
    report_only = vars(args).pop('report', False)
    args.checkml = args.checkml or report_only
    if getattr(args, 'destination', None) is not None:
        selected = [name for name in ('curate', 'generate', 'verify', 'predict', 'aqme', 'checkml')
                    if getattr(args, name, False)]
        if len(selected) != 1 or selected[0] not in ('curate', 'generate', 'verify', 'predict'):
            raise ValueError('destination supports one CURATE, GENERATE, VERIFY or PREDICT module at a time. '
                             'For a full workflow, use a separate working directory.')

    training_selected = any((args.curate, args.generate, args.verify, args.predict))
    full_workflow = args.aqme or not (training_selected or args.checkml or args.cheers)
    if args.aqme:
        from robert.aqme import require_aqme
        require_aqme()
        args = set_aqme_args(args)

    if full_workflow:
        # A previous standalone evaluation must not label training reports.
        eval_folder = Path.cwd() / 'CHECKML'
        if eval_folder.exists():
            shutil.rmtree(eval_folder)
        args = missing_inputs(args, 'full_workflow', print_err=True)

    def training_options():
        # The stage-selection flag must not enable fixed-feature evaluation
        # inside CURATE/GENERATE/VERIFY/PREDICT during model development.
        return {**vars(args), 'checkml': False}

    if args.aqme:
        aqme(**training_options())
        args.csv_name = Path(os.path.dirname(args.csv_name)).joinpath(f'AQME-ROBERT_{args.descp_lvl}_{os.path.basename(args.csv_name)}')
        if args.csv_test != '':
            args.csv_test = Path(os.path.dirname(args.csv_test)).joinpath(f'AQME-ROBERT_{args.descp_lvl}_{os.path.basename(args.csv_test)}')

    if args.curate or full_workflow:
        curate(**training_options())

    if full_workflow:
        # GENERATE reads CURATE's selected descriptors and saved options.
        args.y = ''
        args.discard = []
        args.csv_name = ''

    if args.generate or full_workflow:
        generate(**training_options())
    if args.verify or full_workflow:
        verify(**training_options())
    if args.predict or full_workflow:
        predict(**training_options())

    if args.checkml or full_workflow:
        print('o  Starting CheckML module', flush=True)
        if full_workflow or training_selected or report_only or not args.csv_name:
            # Report the trained models and their recorded diagnostics.
            from checkml.report import report
            report(**training_options())
        else:
            # A supplied CSV/model uses CheckML's complete evaluation entry point.
            from checkml import checkml
            checkml(**vars(args))

    if args.cheers:
        print('o  This module was designed to thank ROBERT Paton, who was a mentor to me throughout my years at Colorado State University, and who introduced me to the field of cheminformatics. Cheers mate!\n')


def cli():
    """Translate expected workflow failures into a nonzero command exit status."""
    try:
        main()
    except (RobertError, ValueError, OSError, EOFError) as error:
        print(f'ROBERT failed: {error}', file=sys.stderr)
        return 1
    return 0


def set_aqme_args(args):
    """
    Changes arguments to couple AQME with ROBERT
    """

    if os.path.exists(args.csv_name):
        aqme_df = read_csv(args.csv_name)
    else:
        print(f'\nx  The path of your CSV file doesn\'t exist! You specified: {args.csv_name}')
        raise RobertError()

    # list of potential arguments from CSV inputs in AQME
    aqme_args = ['smiles','charge','mult','complex_type','geom','constraints_atoms','constraints_dist','constraints_angle','constraints_dihedral','sample']

    # ignore the names and SMILES of the molecules
    remove = []
    for column in args.ignore:
        if column.lower() in aqme_args:
            remove.append(column)
    for column in remove:
        args.ignore.remove(column)
    if 'code_name' in args.ignore:
        args.ignore.remove('code_name')
    for column in aqme_df.columns:
        if column.lower() == 'code_name' and args.names == '':
            args.names = column

    return args


if __name__ == "__main__":
    main()


# Python's child-module import sets robert.robert on the parent package. Keep
# that name callable even when a client imported the CLI module first.
if __name__ != '__main__':
    import types as _types

    class _CallableCLI(_types.ModuleType):
        def __call__(self, *args, **kwargs):
            from robert.api import robert as run_csv_workflow
            return run_csv_workflow(*args, **kwargs)

    sys.modules[__name__].__class__ = _CallableCLI
