"""Interpret the declared raw-value decoding attributes shared by the file formats."""

from dataclasses import dataclass
from math import isfinite, isnan
from typing import Any

import numpy as np

PACKING_ATTRIBUTES = (
    '_Unsigned',
    '_FillValue',
    'missing_value',
    'valid_range',
    'valid_min',
    'valid_max',
    'scale_factor',
    'add_offset',
)
MASK_ATTRIBUTES = ('_FillValue', 'missing_value')
RANGE_ATTRIBUTES = ('valid_range', 'valid_min', 'valid_max')
AFFINE_ATTRIBUTES = ('scale_factor', 'add_offset')

Number = int | float
MaskCode = Number | str


class InvalidAttribute(ValueError):
    def __init__(self, names: tuple[str, ...], reason: str):
        super().__init__(reason)
        self.names = names


@dataclass(frozen=True)
class Encoding:
    unsigned: bool
    missing: frozenset[MaskCode]
    bounds: tuple[Number | None, Number | None]
    scale: float
    offset: float
    precision: str | None


def json_value(value: Any) -> Any:
    """Represent NetCDF metadata scalars and arrays as strict JSON values."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    if isinstance(value, float) and not isfinite(value):
        if isnan(value):
            return 'NaN'
        return 'Infinity' if value > 0 else '-Infinity'
    return value


def attribute_details(attrs: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    details = {}
    for name in names:
        if name in attrs:
            value = np.asarray(attrs[name])
            dtype = 'text' if value.dtype.kind in 'SU' else value.dtype.name
            details[name] = {'dtype': dtype, 'value': json_value(value)}
    return details


def _unsigned(attrs: dict[str, Any], dtype: np.dtype) -> bool:
    if '_Unsigned' not in attrs:
        return False
    value = attrs['_Unsigned']
    if not isinstance(value, str) or value not in ('true', 'True', 'false', 'False'):
        raise InvalidAttribute(('_Unsigned',), 'Expected true or false as a text attribute.')
    if dtype.kind != 'i':
        raise InvalidAttribute(
            ('_Unsigned',), 'This convention requires a signed integer variable.'
        )
    return value in ('true', 'True')


def _raw_values(
    attrs: dict[str, Any], name: str, dtype: np.dtype, unsigned: bool
) -> tuple[Number, ...]:
    array = np.asarray(attrs[name])
    if name == 'missing_value':
        valid_shape = array.ndim <= 1 and array.size > 0
    elif name == 'valid_range':
        valid_shape = array.shape == (2,)
    else:
        valid_shape = array.ndim == 0
    if not valid_shape:
        raise InvalidAttribute((name,), 'Unexpected scalar or vector shape.')
    same_type = array.dtype.name == dtype.name
    wider_byte_bound = (
        name in RANGE_ATTRIBUTES
        and dtype.name == 'int8'
        and array.dtype.kind == 'i'
        and array.dtype.itemsize > 1
    )
    if not same_type and not wider_byte_bound:
        raise InvalidAttribute((name,), f'Expected stored data type {dtype.name}.')
    values = array.ravel().tolist()
    if unsigned and same_type:
        modulus = 1 << (8 * dtype.itemsize)
        values = [value % modulus for value in values]
    if wider_byte_bound:
        minimum, maximum = (0, 255) if unsigned else (-128, 127)
        if any(not minimum <= value <= maximum for value in values):
            raise InvalidAttribute(
                (name,), 'Byte bound lies outside the interpreted storage domain.'
            )
    return tuple(values)


def _bounds(
    attrs: dict[str, Any],
    dtype: np.dtype,
    unsigned: bool,
) -> tuple[Number | None, Number | None]:
    if 'valid_range' in attrs:
        if 'valid_min' in attrs or 'valid_max' in attrs:
            raise InvalidAttribute(
                RANGE_ATTRIBUTES, 'valid_range cannot coexist with split bounds.'
            )
        lower, upper = _raw_values(attrs, 'valid_range', dtype, unsigned)
    else:
        lower = (
            _raw_values(attrs, 'valid_min', dtype, unsigned)[0] if 'valid_min' in attrs else None
        )
        upper = (
            _raw_values(attrs, 'valid_max', dtype, unsigned)[0] if 'valid_max' in attrs else None
        )
    if any(value is not None and not isfinite(value) for value in (lower, upper)):
        raise InvalidAttribute(RANGE_ATTRIBUTES, 'Range bounds must be finite.')
    if lower is not None and upper is not None and lower > upper:
        raise InvalidAttribute(RANGE_ATTRIBUTES, 'The lower bound exceeds the upper bound.')
    if dtype.kind in 'iu':
        info = np.iinfo(np.dtype(f'u{dtype.itemsize}') if unsigned else dtype)
        lower = None if lower == info.min else lower
        upper = None if upper == info.max else upper
    return lower, upper


def _mask(
    attrs: dict[str, Any],
    dtype: np.dtype,
    unsigned: bool,
    bounds: tuple[Number | None, Number | None],
) -> frozenset[MaskCode]:
    lower, upper = bounds
    sentinels: set[MaskCode] = set()
    for key in MASK_ATTRIBUTES:
        if key in attrs:
            for value in _raw_values(attrs, key, dtype, unsigned):
                if isinstance(value, float) and isnan(value):
                    sentinels.add('NaN')
                elif (lower is None or value >= lower) and (upper is None or value <= upper):
                    sentinels.add(value)
    return frozenset(sentinels)


def _affine(attrs: dict[str, Any]) -> tuple[float, float, str | None]:
    values = {'scale_factor': 1.0, 'add_offset': 0.0}
    types: set[str] = set()
    for name in AFFINE_ATTRIBUTES:
        if name not in attrs:
            continue
        coefficient = np.asarray(attrs[name])
        if coefficient.ndim != 0 or coefficient.dtype.name not in ('float32', 'float64'):
            raise InvalidAttribute(
                (name,), 'An affine attribute must be a float32 or float64 scalar.'
            )
        value = coefficient.item()
        if not isfinite(value) or (name == 'scale_factor' and value == 0):
            raise InvalidAttribute((name,), 'Expected a finite coefficient and a nonzero scale.')
        values[name] = value
        types.add(coefficient.dtype.name)
    if len(types) == 2:
        raise InvalidAttribute(AFFINE_ATTRIBUTES, 'Scale and offset must have the same dtype.')
    return values['scale_factor'], values['add_offset'], next(iter(types), None)


def parse_encoding(
    attrs: dict[str, Any],
    dtype: np.dtype,
) -> tuple[Encoding | None, list[InvalidAttribute]]:
    errors: list[InvalidAttribute] = []
    try:
        unsigned = _unsigned(attrs, dtype)
    except InvalidAttribute as exc:
        errors.append(exc)
        unsigned = False
    try:
        bounds = _bounds(attrs, dtype, unsigned)
    except InvalidAttribute as exc:
        errors.append(exc)
        bounds = (None, None)
    try:
        missing = _mask(attrs, dtype, unsigned, bounds)
    except InvalidAttribute as exc:
        errors.append(exc)
        missing = frozenset()
    try:
        scale, offset, precision = _affine(attrs)
    except InvalidAttribute as exc:
        errors.append(exc)
        scale, offset, precision = 1.0, 0.0, None
    if errors:
        return None, errors
    return Encoding(unsigned, missing, bounds, scale, offset, precision), errors
