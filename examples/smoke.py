"""Check the installed package through its JSON command line interface."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from make_shards import make_shard


def main() -> None:
    with TemporaryDirectory(prefix='cf-audit-smoke-') as directory:
        root = Path(directory)
        first = root / 'reference.nc'
        matching = root / 'matching.nc'
        different = root / 'different.nc'
        make_shard(first, 0.5, 'NETCDF3_CLASSIC')
        make_shard(matching, 0.5, 'NETCDF4')
        make_shard(different, 0.25, 'NETCDF4')

        cases = ((matching, 0, 'compatible'), (different, 1, 'conflict'))
        outputs = []
        for shard, exit_code, status in cases:
            result = subprocess.run(
                [sys.executable, '-I', '-m', 'cf_packing_audit', '--json', str(first), str(shard)],
                capture_output=True,
                check=False,
                text=True,
            )
            if result.returncode != exit_code:
                raise RuntimeError(
                    f'Expected exit code {exit_code}: {result.stdout} {result.stderr}'
                )
            report = json.loads(result.stdout)
            if report['schema_version'] != 1 or report['status'] != status:
                raise RuntimeError(f'Unexpected audit report: {report}')
            codes = [item['code'] for item in report['findings']]
            if status == 'conflict' and 'scale_factor' not in codes:
                raise RuntimeError(f'Expected scale_factor finding: {report}')
            outputs.append({'status': status, 'exit_code': exit_code, 'findings': codes})
    print(json.dumps({'checks': outputs}))


if __name__ == '__main__':
    main()
