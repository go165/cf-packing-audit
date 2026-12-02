"""Compare one reference NetCDF header with each subsequent shard."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import netCDF4
import numpy as np

from ._encoding import (
    AFFINE_ATTRIBUTES,
    MASK_ATTRIBUTES,
    PACKING_ATTRIBUTES,
    RANGE_ATTRIBUTES,
    attribute_details,
    json_value,
    parse_encoding,
)

Severity = Literal['conflict', 'unverified', 'note']
Status = Literal['conflict', 'unverified', 'compatible']


@dataclass(frozen=True)
class Finding:
    """A decoding difference or a limitation observed in a shard pair."""

    severity: Severity
    code: str
    shard_file: str
    variable: str | None
    message: str
    reference: Any = None
    shard: Any = None


@dataclass(frozen=True)
class AuditReport:
    """Findings from comparing each shard to the first input."""

    reference_file: str
    shard_files: tuple[str, ...]
    compared_variables: int
    findings: tuple[Finding, ...]

    @property
    def status(self) -> Status:
        severities = {item.severity for item in self.findings}
        if 'conflict' in severities:
            return 'conflict'
        if 'unverified' in severities:
            return 'unverified'
        return 'compatible'

    @property
    def exit_code(self) -> int:
        return {'compatible': 0, 'conflict': 1, 'unverified': 2}[self.status]

    def as_dict(self) -> dict[str, Any]:
        """Return a strict-JSON-compatible versioned report."""
        return {
            'schema_version': 1,
            'status': self.status,
            'reference_file': self.reference_file,
            'shard_files': list(self.shard_files),
            'compared_variables': self.compared_variables,
            'findings': [asdict(item) for item in self.findings],
        }


@dataclass(frozen=True)
class _Variable:
    dtype: np.dtype | None
    stored_type: str
    attrs: dict[str, Any]
    prefill: dict[str, Any] | None


def _read_header(path: Path) -> dict[str, _Variable]:
    if not path.is_file():
        raise FileNotFoundError(f'Expected a local NetCDF file at {path}')
    result = {}
    with netCDF4.Dataset(path, 'r') as root:
        classic = root.data_model.startswith('NETCDF3')
        groups = [('', root)]
        while groups:
            prefix, group = groups.pop()
            for name, variable in group.variables.items():
                datatype = variable.datatype
                primitive = isinstance(datatype, np.dtype) and datatype.kind in 'iuf'
                attrs = {
                    key: variable.getncattr(key)
                    for key in variable.ncattrs()
                    if key in PACKING_ATTRIBUTES
                }
                prefill = None
                if primitive:
                    value = json_value(variable.get_fill_value())
                    if classic:
                        policy = 'not recorded in NetCDF3'
                    else:
                        policy = 'disabled' if value is None else 'enabled'
                    prefill = {'policy': policy, 'value': value}
                if isinstance(datatype, np.dtype):
                    stored_type = datatype.name
                elif variable.dtype is str:
                    stored_type = 'str'
                else:
                    stored_type = f'{type(datatype).__name__} ({variable.dtype})'
                result[f'{prefix}/{name}'] = _Variable(
                    datatype if primitive else None, stored_type, attrs, prefill
                )
            groups.extend((f'{prefix}/{name}', child) for name, child in group.groups.items())
    return result


def _find_differences(
    reference: _Variable,
    shard: _Variable,
    path: str,
    name: str,
) -> tuple[bool, list[Finding]]:
    findings: list[Finding] = []

    def add(
        severity: Severity,
        code: str,
        message: str,
        left: Any = None,
        right: Any = None,
    ) -> None:
        findings.append(Finding(severity, code, path, name, message, left, right))

    if reference.dtype is None or shard.dtype is None:
        add(
            'unverified',
            'unsupported_type',
            'Expected primitive numerical storage in both files.',
            reference.stored_type,
            shard.stored_type,
        )
        return False, findings

    if reference.stored_type != shard.stored_type:
        add(
            'conflict',
            'storage_dtype',
            'Raw storage types differ. Conversion may change raw values.',
            reference.stored_type,
            shard.stored_type,
        )
        return True, findings

    left, left_errors = parse_encoding(reference.attrs, reference.dtype)
    right, right_errors = parse_encoding(shard.attrs, shard.dtype)
    for side, errors in (('reference', left_errors), ('shard', right_errors)):
        for error in errors:
            add(
                'unverified',
                'invalid_metadata',
                f'{side.capitalize()}: {error}',
                attribute_details(reference.attrs, error.names),
                attribute_details(shard.attrs, error.names),
            )
    if reference.prefill != shard.prefill:
        add(
            'note',
            'prefill_policy',
            'Prefill metadata differs. Written cells were not inspected.',
            reference.prefill,
            shard.prefill,
        )
    if left is None or right is None:
        return False, findings

    comparisons = (
        (
            'unsigned',
            left.unsigned,
            right.unsigned,
            ('_Unsigned',),
            'The same signed raw bits can represent different logical values.',
        ),
        (
            'valid_bounds',
            left.bounds,
            right.bounds,
            RANGE_ATTRIBUTES,
            'Values outside the declared inclusive bounds are treated as missing.',
        ),
        (
            'mask_codes',
            left.missing,
            right.missing,
            MASK_ATTRIBUTES,
            'Different raw values may be treated as missing.',
        ),
        (
            'scale_factor',
            left.scale.hex(),
            right.scale.hex(),
            ('scale_factor',),
            'The multiplier can change the decoded value of a raw code.',
        ),
        (
            'add_offset',
            left.offset.hex(),
            right.offset.hex(),
            ('add_offset',),
            'The offset can change the decoded value of a raw code.',
        ),
        (
            'affine_precision',
            left.precision,
            right.precision,
            AFFINE_ATTRIBUTES,
            'Unpacking precision differs. The decoded dtype or rounding can change.',
        ),
    )
    for code, before, after, attrs, message in comparisons:
        if before != after:
            add(
                'conflict',
                code,
                message,
                attribute_details(reference.attrs, attrs),
                attribute_details(shard.attrs, attrs),
            )
    return True, findings


def audit(
    paths: Iterable[str | Path],
    *,
    variables: Iterable[str] | None = None,
) -> AuditReport:
    """Compare local NetCDF headers without reading any variable values.

    The first file supplies the reference metadata for every shard comparison.
    By default, inspect primitive numerical variables and variables with packing
    attributes. Names in an explicit selection can be absolute group paths.
    """
    files = tuple(Path(path) for path in paths)
    if len(files) < 2:
        raise ValueError('Supply at least two local NetCDF files.')
    selected = None
    if variables is not None:
        normalized = [name.removeprefix('/') for name in variables]
        if not normalized or any(not part for name in normalized for part in name.split('/')):
            raise ValueError('Variable names must be nonempty NetCDF paths.')
        selected = {f'/{name}' for name in normalized}

    reference = _read_header(files[0])
    findings = []
    compared = 0
    for file in files[1:]:
        shard = _read_header(file)
        if selected is None:
            names = {
                name
                for header in (reference, shard)
                for name, variable in header.items()
                if variable.dtype is not None or variable.attrs
            }
        else:
            names = selected
        for name in sorted(names):
            left, right = reference.get(name), shard.get(name)
            if left is None or right is None:
                findings.append(
                    Finding(
                        'unverified',
                        'missing_variable',
                        str(file),
                        name,
                        'The variable is absent from the reference, the shard, or both.',
                        left is not None,
                        right is not None,
                    )
                )
            else:
                complete, differences = _find_differences(left, right, str(file), name)
                compared += complete
                findings.extend(differences)
    if not compared and not findings:
        findings.append(
            Finding(
                'unverified',
                'no_numerical_variables',
                str(files[1]),
                None,
                'The files have no selected numerical variables to compare.',
            )
        )
    return AuditReport(str(files[0]), tuple(map(str, files[1:])), compared, tuple(findings))
