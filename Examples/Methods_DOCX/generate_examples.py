"""Generate illustrative DOCX files; every value below is hypothetical."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

from docx import Document
from checkml.methods_report import write_methods_report
from robert._internal._provenance import generation_record
from robert._internal._rf_objective import PROTOCOL, RF_WEIGHTS
from robert._version import ROBERT_VERSION


def generate_examples():
    folder = Path(__file__).parent / 'Updated'
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(
        model_type='reg', model='RF', robert_version=ROBERT_VERSION,
        score_interpolation=8.3, score_boundary=6.0,
        subscores=dict(flawed=0, cv=1.8, test=1.6, train_val_gap=1.7,
                       cv_vs_test=1.7, stability=1.5, high_prediction=1.4,
                       high_spearman=.7, high_degradation=.8, low_prediction=1.,
                       low_spearman=.5, low_degradation=.4, leverage=1.2),
        raw=dict(r2_cv=.84, r2_test=.81, scaled_rmse_cv=9.8, scaled_rmse_test=10.6),
        cv_test=[
            dict(check='Interpolation (1-6)', status='Pass', difference_pct=8.4),
            dict(check='Extrapolation to higher y values (1)', status='Unclear', difference_pct=22.5),
            dict(check='Extrapolation to lower y values (2)', status='Warning', difference_pct=41.2),
            dict(check='Descriptor-space extrapolation (3)', status='Pass', difference_pct=11.3)],
        warnings=dict(
            severe=['Predictions at the lower end of the response range have limited independent validation.'],
            moderate=['Some descriptors show low permutation importance; review whether they are needed.']))
    parameters = dict(
        model='RF', type='reg', y='Target', names='Name',
        X_descriptors=json.dumps(['descriptor_1', 'descriptor_2', 'descriptor_3']),
        seed=0, kfold=5, repeat_kfolds=10, split='EVEN', error_type='rmse',
        optimization_protocol=PROTOCOL, objective_weights=json.dumps(RF_WEIGHTS),
        params=json.dumps(dict(n_estimators=120, max_depth=10, min_samples_split=4,
                               min_samples_leaf=2, max_features=.8, ccp_alpha=.002,
                               max_samples=.9, random_state=0)))
    args = SimpleNamespace(model=['RF', 'GB', 'NN', 'MVL'], seed=0, kfold=5,
                           repeat_kfolds=10, split='EVEN', init_points=10, n_iter=10)
    generation = generation_record(SimpleNamespace(args=args), 'RF',
                                   dict(y_train=range(80), y_test=range(20)))
    generation['evaluations'] = 20
    curation = dict(
        robert_version=ROBERT_VERSION, initial_descriptor_count=60,
        training_count=80, test_count=20,
        options=dict(corr_filter_x=True, corr_filter_y=False, thres_x=.7,
                     rfecv_filter=True, kfold=5, repeat_kfolds=10, seed=0,
                     split='EVEN', partition_strategy='EVEN', error_type='rmse',
                     **{'RFECV/PFI stage triggered': True}),
        selection={'RF': dict(method='RFECV', descriptor_count=3, descriptor_limit=27)})
    base = dict(dataset_filename='illustrative_dataset.csv', entry_count=100,
                cv_count=80, test_count=20)
    automatic = dict(base, curation=curation, generation=generation)
    aqme = copy.deepcopy(automatic)
    aqme['curation']['feature_generation'] = dict(
        software='AQME', version='2.1.0',
        options=dict(descriptor_level='interpret', smiles_columns=['SMILES']),
        workflow_command=['robert', '--aqme', '--csv_name', 'molecules.csv', '--y', 'Target',
                          '--qdescp_keywords', '--sample 25'],
        commands=[['python', '-u', '-m', 'aqme', '--qdescp', '--input', 'AQME_indiv.csv',
                   '--program', 'xtb', '--csv_name', 'AQME_indiv.csv', '--nprocs', '4',
                   '--robert', '--sample', '25']])
    paths = []
    for stem, metadata in [('CheckML_example', automatic),
                           ('CheckML_example_manual', base),
                           ('CheckML_example_aqme', aqme)]:
        path = write_methods_report(folder / (stem + '.pdf'), result=result,
                                    metadata=metadata, parameters=parameters)
        document = Document(path)
        note = document.paragraphs[1].insert_paragraph_before(
            'ILLUSTRATIVE EXAMPLE: All dataset details, software invocations, model settings, '
            'scores, diagnostics and warnings are hypothetical and demonstrate the updated '
            'formatting. The named CSV and companion PDF are illustrative references.')
        note.runs[0].bold = True
        document.core_properties.subject = 'Illustrative example with hypothetical results'
        document.save(path)
        text = '\n'.join(p.text for p in Document(path).paragraphs)
        assert 'Additional model selection or tuning' not in text
        if metadata.get('curation'):
            assert 'Final feature selection: [COMPLETE:' not in text
            assert 'Data used for feature selection: [COMPLETE:' not in text
            assert 'Model choice and hyperparameter search: Recorded ROBERT GENERATE:' in text
        else:
            assert 'Final feature selection: [COMPLETE:' in text
            assert 'Model choice and hyperparameter search: [COMPLETE:' in text
        assert ('Initial feature pool: [COMPLETE:' in text) == ('feature_generation' not in metadata.get('curation', {}))
        paths.append(path)
    return paths


if __name__ == '__main__':
    for path in generate_examples():
        print(path.resolve())
