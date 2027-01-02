"""
Parameters
----------

    csv_name : str, default=''
        Name of the CSV file containing the database with SMILES and code_name columns. A path can be provided (i.e. 'C:/Users/FOLDER/FILE.csv'). 
    destination : str, default=None,
        Directory to create the output file(s).
    varfile : str, default=None
        Option to parse the variables using a yaml file (specify the filename, i.e. varfile=FILE.yaml).  
    y : str, default=''
        Name of the column containing the response variable in the input CSV file (i.e. 'solubility'). 
    qdescp_keywords : str, default=''    
        Add extra keywords to the AQME-QDESCP run (i.e. qdescp_keywords="--qdescp_atoms ['Ir']")
    descp_lvl : str, default='interpret'
        Type of descriptor to be used in the AQME-ROBERT workflow. Options are 'interpret', 'denovo' or 'full'.

"""
#####################################################.
#         This file stores the AQME class           #
#     used to perform the AQME-ROBERT workflow      #
#####################################################.

import os
import glob
import subprocess
import time
import shutil
import sys
from robert._internal._errors import RobertError
from robert._internal._output import protected_workflow
from pathlib import Path
import pandas as pd
from robert.utils import (load_variables,
    finish_print,
    load_database,
    is_smiles_column
    )

# list of potential arguments from CSV inputs in AQME
aqme_args = ['charge','mult','complex_type','geom','constraints_atoms','constraints_dist','constraints_angle','constraints_dihedral','sample']


def require_aqme():
    """Require optional AQME with complete setup guidance when imports fail."""
    try:
        from aqme.qprep import qprep
    except ImportError as error:
        raise RobertError(
            "The --aqme option requires a working AQME installation. Install AQME "
            "and all its descriptor-generation dependencies, including Open Babel "
            "and xTB, in the active ROBERT environment. AQME 2.1.0 requires Python "
            "3.14, Open Babel 3.2.1, xTB 6.8.0, TBLITE 0.8.0 and tblite-python "
            "0.8.0. Follow the installation "
            "instructions at https://aqme.readthedocs.io/en/latest/Quickstart/setup.html."
        ) from error


class aqme:
    """
    Class containing all the functions from the AQME module.

    Parameters
    ----------
    kwargs : argument class
        Specify any arguments from the AQME module (for a complete list of variables, visit the ROBERT documentation)
    """

    @protected_workflow
    def __init__(self, **kwargs):

        start_time = time.time()

        # load default and user-specified variables
        self.args = load_variables(kwargs, "aqme")

        # check if AQME is installed (required for this module)
        _ = self.init_aqme()

        # run an AQME workflow, which includes CSEARCH and QDESCP jobs
        self = self.run_csearch_qdescp(self.args.csv_name)

        # run an AQME workflow for the test set (if any)
        if self.args.csv_test != '':
            _ = self.run_csearch_qdescp(self.args.csv_test,aqme_test=True)

        # move AQME output files (remove previous runs as well)
        _ = move_aqme()

        # finish the printing of the AQME info file
        _ = finish_print(self,start_time,'AQME')


    def run_csearch_qdescp(self,csv_target,aqme_test=False):
        '''
        Runs CSEARCH and QDESCP jobs in AQME
        '''
        
        # load database just to perform data checks (i.e. no need to run AQME if the specified y is not
        # in the database, since the program would crush in the subsequent CURATE job)
        job_type = 'aqme'
        path_sdf = Path(f'{os.getcwd()}/CSEARCH/sdf_temp')
        if aqme_test:
            job_type = 'aqme_test'
            if not path_sdf.exists():
                path_sdf.mkdir(exist_ok=True, parents=True)

        # move the SDF files from the csv_name run (otherwise, the xTB calcs are repeated in csv_test)
        else:
            if path_sdf.exists():
                shutil.rmtree(path_sdf)
            path_sdf.mkdir(exist_ok=True, parents=True)
            for sdf_file in glob.glob(f'{os.getcwd()}/CSEARCH/*.sdf'):
                new_sdf = path_sdf.joinpath(os.path.basename(sdf_file))
                if os.path.exists(new_sdf):
                    os.remove(new_sdf)
                shutil.move(sdf_file, new_sdf)
                      
        # Load database
        csv_df,_,_ = load_database(self,csv_target,job_type,print_info=False)

        names = csv_df['code_name'].astype(str)
        if (csv_df['code_name'].isna().any() or names.str.strip().eq('').any()
                or names.duplicated().any()):
            raise ValueError('AQME inputs require unique, nonempty code_name values.')
        # Join each descriptor block to the original molecule IDs. AQME may reorder
        # rows or omit failed calculations, independently for each SMILES column.
        csv_result = csv_df.copy()
        csv_result.index = pd.Index(names, name='code_name')
        descriptor_blocks = 0
        commands = []

         # avoid running calcs with special signs (i.e. *)
        for name_csv_indiv in csv_df['code_name']:
            if '*' in f'{name_csv_indiv}':
                self.args.log.write(f"\nx  WARNING! The names provided in the CSV contain * (i.e. {name_csv_indiv}). Please, remove all the * characters.")
                self.args.log.finalize()
                raise RobertError()

        # find if there is more than one SMILES column in the CSV file
        for column in csv_df.columns:
            if is_smiles_column(column):
                
                self.args.ignore.append(column)

                # create individual csv file for each SMILES column
                csv_temp = csv_df[['code_name', column] + [col for col in csv_df.columns if col.lower() in aqme_args]].copy()
                csv_temp.columns = ['code_name', 'SMILES'] + [col for col in csv_temp.columns if col.lower() in aqme_args]
                
                if column.upper() == "SMILES":
                    smi_suffix = None
                    csv_temp.to_csv('AQME_indiv.csv', index=False)
                    aqme_indv_name = 'AQME_indiv'
                else:
                    smi_suffix = column.split("_", 1)[1]
                    csv_temp['code_name'] = csv_temp['code_name'].astype(str) + '_' + smi_suffix
                    csv_temp.to_csv(f'AQME_indiv_{smi_suffix}.csv', index=False)
                    aqme_indv_name = f'AQME_indiv_{smi_suffix}'

                # run AQME-QDESCP to generate descriptors
                output_path = Path(f'AQME-ROBERT_{self.args.descp_lvl}_{aqme_indv_name}.csv')
                # A successful subprocess must produce this run's output, not reuse an old file.
                if output_path.exists():
                    output_path.unlink()
                python_executable = sys.executable or 'python'
                cmd_qdescp = [python_executable,'-u', '-m', 'aqme', '--qdescp', '--input', f'{aqme_indv_name}.csv', '--program', 'xtb', '--csv_name', f'{aqme_indv_name}.csv', '--nprocs', f'{self.args.nprocs}', '--robert']
                _ = self.run_aqme(cmd_qdescp, self.args.qdescp_keywords)
                commands.append(list(cmd_qdescp))

                descriptors = self.load_aqme_descriptors(csv_temp, output_path)
                if smi_suffix is not None:
                    descriptors = descriptors.add_suffix(f'_{smi_suffix}')
                # Remove the per-calculation ID suffix using the input ID mapping.
                source_ids = dict(zip(csv_temp['code_name'].astype(str), names))
                descriptors = descriptors.rename(index=source_ids)
                csv_result = csv_result.join(descriptors, how='left', validate='one_to_one')
                descriptor_blocks += 1

        # Restore cached SDFs once, after every SMILES column has been processed.
        if aqme_test:
            for sdf_file in glob.glob(f'{path_sdf}/*.sdf'):
                new_sdf = Path(f'{os.getcwd()}/CSEARCH').joinpath(os.path.basename(sdf_file))
                shutil.move(sdf_file, new_sdf)
            shutil.rmtree(path_sdf)

        aqme_db = f'AQME-ROBERT_{self.args.descp_lvl}_{Path(csv_target).name}'

        if descriptor_blocks:
            csv_result.to_csv(aqme_db, index=False)


        # if no qdesc_atom is set, only keep molecular properties and discard atomic properties
        # ensure that the AQME database was successfully created
        if not descriptor_blocks:
            self.args.log.write(f"\nx  The initial AQME descriptor protocol did not create any CSV output!")
            raise RobertError()
        
        # remove atomic properties if no SMARTS patterns were selected in qdescp
        if 'qdescp_atoms' not in self.args.qdescp_keywords:
            _ = filter_atom_prop(aqme_db,csv_df)

        # remove arguments from CSV inputs in AQME
        _ = filter_aqme_args(aqme_db)

        from importlib.metadata import PackageNotFoundError, version
        from robert._internal._provenance import record_feature_generation
        aqme_version = getattr(sys.modules.get('aqme'), '__version__', None)
        if not aqme_version:
            try:
                aqme_version = version('aqme')
            except PackageNotFoundError:
                aqme_version = 'not recorded'
        record_feature_generation(
            aqme_db, version=aqme_version, commands=commands,
            workflow_command=['robert', *sys.argv[1:]] if getattr(self.args, 'command_line', False) else None,
            options=dict(descriptor_level=self.args.descp_lvl, qdescp_keywords=self.args.qdescp_keywords,
                         source_csv=Path(csv_target).name,
                         smiles_columns=[col for col in csv_df if is_smiles_column(col)]),
        )
        
        # delete AQME_indiv*.csv files
        for file in glob.glob('*QME_indiv*.csv'):
            os.remove(file)
        
        # this returns stores options just in case csv_test is included
        return self

    def load_aqme_descriptors(self, csv_input, output_path):
        """Align one AQME output to its input IDs before removing metadata columns."""
        if not output_path.is_file():
            raise FileNotFoundError(f'AQME did not create the expected descriptor output: {output_path}')
        # The converter preserves numeric-looking IDs and names such as "NA".
        output = pd.read_csv(output_path, encoding='utf-8', converters={'code_name': str})
        if 'code_name' not in output.columns:
            raise ValueError(f'AQME output {output_path} has no code_name column.')
        ids = output['code_name']
        if ids.isna().any() or ids.str.strip().eq('').any() or ids.duplicated().any():
            raise ValueError(f'AQME output {output_path} has empty or duplicate code_name values.')

        expected = csv_input['code_name'].astype(str)
        unexpected = ids[~ids.isin(expected)].tolist()
        if unexpected:
            raise ValueError(f'AQME output {output_path} contains unexpected code_name values: {unexpected}')
        missing = expected[~expected.isin(ids)].tolist()
        if missing:
            self.args.log.write(
                f'\nx  WARNING! AQME returned no descriptors for {missing} in {output_path}. '
                'These molecules were retained with missing descriptor values.'
            )

        aligned = output.set_index('code_name').reindex(expected)
        aligned['SMILES'] = csv_input['SMILES'].to_numpy()
        descriptors = aligned.drop(columns=['SMILES'] + aqme_args, errors='ignore')
        if descriptors.shape[1] == 0:
            raise ValueError(f'AQME output {output_path} contains no descriptor columns.')
        # Reuse equivalent entries only when the SMILES and calculation options agree
        # (the same SMILES with a different charge/multiplicity is a different system).
        group_columns = ['SMILES'] + [col for col in csv_input if col.lower() in aqme_args]
        groups = [pd.Series(csv_input[col].to_numpy(), index=descriptors.index) for col in group_columns]
        return descriptors.fillna(descriptors.groupby(groups, dropna=False).transform('first'))

    def run_aqme(self,command,extra_keywords):
        '''
        Function that runs the AQME jobs
        '''

        if extra_keywords != '':
            for keyword in extra_keywords.split():
                command.append(keyword)

        subprocess.run(command, check=True)


    def init_aqme(self):
        '''
        Checks whether AQME is installed
        '''
        
        try:
            require_aqme()
        except RobertError as error:
            self.args.log.write(f"x  {error}")
            raise


def filter_atom_prop(aqme_db, csv_df):
    '''
    Function that filters off atomic properties if no atom was selected in the --qdescp_atoms option
    '''
    
    aqme_df = pd.read_csv(aqme_db, encoding='utf-8')
    for column in aqme_df.columns:
        if column == 'DBSTEP_Vbur':
            aqme_df = aqme_df.drop(column, axis=1)
        # remove lists of atomic properties (skip columns from AQME arguments)
        elif (pd.api.types.is_object_dtype(aqme_df[column].dtype)
              or pd.api.types.is_string_dtype(aqme_df[column].dtype)) and column.lower() not in aqme_args:
            # use the first non-missing value instead of row 0, since AQME can fail for the
            # first molecule specifically and leave a NaN there (not iterable, unlike a string)
            first_valid = aqme_df[column].dropna()
            if not first_valid.empty and '[' in str(first_valid.iloc[0]) and column not in csv_df.columns:
                aqme_df = aqme_df.drop(column, axis=1)
    os.remove(aqme_db)
    _ = aqme_df.to_csv(f'{aqme_db}', index=None, header=True)


def filter_aqme_args(aqme_db):
    '''
    Function that filters off AQME arguments in CSV inputs
    '''
    
    aqme_df = pd.read_csv(aqme_db, encoding='utf-8')
    for column in aqme_df.columns:
        if column.lower() in aqme_args:
            aqme_df = aqme_df.drop(column, axis=1)
    os.remove(aqme_db)
    _ = aqme_df.to_csv(f'{aqme_db}', index = None, header=True)


def move_aqme():
    '''
    Move raw data from AQME-CSEARCH, -CMIN and -QDESCP into the AQME folder.
    '''
    
    for file in glob.glob(f'*'):
        if any(stage in file for stage in ('CSEARCH', 'CMIN', 'QDESCP')):
            if os.path.exists(f'AQME/{file}'):
                if os.path.isdir(f'AQME/{file}'):
                    shutil.rmtree(f'AQME/{file}')
                else:
                    os.remove(f'AQME/{file}')
            shutil.move(file, f'AQME/{file}')
