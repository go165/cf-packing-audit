"""Command line entry point for CF Packing Audit."""

import argparse
import json
import sys
from importlib.metadata import version

from ._audit import audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Compare raw-decoding metadata before concatenating local NetCDF shards.',
    )
    parser.add_argument(
        'files', nargs='*', metavar='FILE', help='Reference file followed by shards'
    )
    parser.add_argument(
        '-v',
        '--variable',
        action='append',
        metavar='PATH',
        help='Variable or group path (repeatable)',
    )
    parser.add_argument('--json', action='store_true', help='Write the versioned report as JSON')
    parser.add_argument('--version', action='version', version=version('cf-packing-audit'))
    args = parser.parse_args(argv)
    try:
        report = audit(args.files, variables=args.variable)
    except (OSError, RuntimeError, ValueError) as exc:
        if args.json:
            print(json.dumps({'schema_version': 1, 'status': 'error', 'message': str(exc)}))
        else:
            print(f'cf-packing-audit: {exc}', file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.as_dict(), indent=2, allow_nan=False))
    else:
        print(f'{report.status}: {report.compared_variables} variable comparisons')
        for item in report.findings:
            location = f'{item.shard_file} {item.variable}' if item.variable else item.shard_file
            print(f'{item.severity} [{item.code}] {location}: {item.message}')
            if item.reference is not None or item.shard is not None:
                print(f'  reference={item.reference!r}, shard={item.shard!r}')
    return report.exit_code
