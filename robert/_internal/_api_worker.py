"""Private API discovery entry point; its working directory belongs to this process."""

import json
from pathlib import Path
import sys


def main(argv=None):
    request_path, result_path, error_path = map(Path, sys.argv[1:] if argv is None else argv)
    try:
        import joblib
        from robert._internal._param_codec import deserialize
        from robert._internal._output import preserve_outputs
        from robert.curate import curate
        from robert.generate import generate
        from robert.verify import verify
        from robert.predict import predict
        from checkml.report import report as checkml_stage
        from robert._internal._evaluation import evaluation_scope
        from robert._internal._parallel import execution_scope

        config = deserialize(request_path.read_text(encoding='utf-8'))
        options = config['options']
        with preserve_outputs(), execution_scope(), evaluation_scope():
            curated = curate(csv_name=config['csv_name'], y=config['y'], names=config['names'], **options)
            options['discard'] = []
            generate(csv_name='', y='', **options)
            from types import SimpleNamespace
            from robert.utils import load_params
            from robert._internal._evaluation import retention_id
            from robert._internal.argument_parser import set_options
            adapter = SimpleNamespace(args=set_options(options))
            adapter.args.log = SimpleNamespace(write=lambda message: None)
            options['_api_retain'] = [retention_id(load_params(adapter, str(path)))
                for path in sorted(Path('GENERATE/Best_model').glob('*/*.csv'))
                if not path.name.endswith('_db.csv')]
            verify(**options)
            predicted = predict(**options)
            results = checkml_stage(**options).results if config['checkml'] or options.get('output_mode') == 'scores' else None
            joblib.dump({'encoder': curated.input_encoder_, 'checkml_results': results,
                         'retained_models': predicted.retained_models}, result_path)
        return 0
    except BaseException as error:
        error_path.write_text(json.dumps({'type': type(error).__name__, 'message': str(error)}), encoding='utf-8')
        print(f'ROBERT API discovery failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
