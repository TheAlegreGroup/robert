"""Private API discovery entry point; its working directory belongs to this process."""

import json
from pathlib import Path
import sys


def main(argv=None):
    request_path, result_path, error_path = map(Path, sys.argv[1:] if argv is None else argv)
    try:
        import joblib
        from robert._param_codec import deserialize
        from robert._output import preserve_outputs
        from robert.curate import curate
        from robert.generate import generate
        from robert.verify import verify
        from robert.predict import predict
        from robert.report import report

        config = deserialize(request_path.read_text(encoding='utf-8'))
        options = config['options']
        with preserve_outputs():
            curated = curate(csv_name=config['csv_name'], y=config['y'], names=config['names'], **options)
            options['discard'] = []
            generate(csv_name='', y='', **options)
            verify(**options)
            predict(**options)
            results = report(**options).results if config['report'] else None
            joblib.dump({'encoder': curated.input_encoder_, 'report_results': results}, result_path)
        return 0
    except BaseException as error:
        error_path.write_text(json.dumps({'type': type(error).__name__, 'message': str(error)}), encoding='utf-8')
        print(f'ROBERT API discovery failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
