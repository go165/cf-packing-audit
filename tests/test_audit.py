import json
import subprocess
import sys

import netCDF4
import numpy as np
import pytest

from cf_packing_audit import audit


def write_shard(
    path,
    *,
    fmt='NETCDF4',
    dtype='i2',
    fill=None,
    attrs=None,
    data=(0, 4, 9),
    name='temperature',
    group=None,
):
    with netCDF4.Dataset(path, 'w', format=fmt) as root:
        root.createDimension('time', len(data))
        container = root.createGroup(group) if group else root
        root.createVariable('station_id', 'S1', ('time',))
        var = container.createVariable(name, dtype, ('time',), fill_value=fill)
        var.setncatts(attrs or {})
        var.set_auto_maskandscale(False)
        var[:] = np.asarray(data, dtype=dtype)
    return path


def decoded(path, variable='temperature'):
    with netCDF4.Dataset(path) as dataset:
        values = dataset[variable][:]
        return values.copy()


def finding(report, code):
    return next(item for item in report.findings if item.code == code)


@pytest.mark.parametrize('fmt', ['NETCDF3_CLASSIC', 'NETCDF4'])
def test_changed_scale_matches_independent_decoder(tmp_path, fmt):
    first = write_shard(
        tmp_path / 'a.nc',
        fmt=fmt,
        fill=-99,
        attrs={'scale_factor': np.float32(0.5), 'add_offset': np.float32(10)},
    )
    next_shard = write_shard(
        tmp_path / 'b.nc',
        fmt=fmt,
        fill=-99,
        attrs={'scale_factor': np.float32(0.25), 'add_offset': np.float32(10)},
    )
    result = audit([first, next_shard])
    assert result.status == 'conflict'
    assert result.compared_variables == 1
    item = finding(result, 'scale_factor')
    assert item.variable == '/temperature'
    assert item.reference == {'scale_factor': {'dtype': 'float32', 'value': 0.5}}
    assert item.shard == {'scale_factor': {'dtype': 'float32', 'value': 0.25}}
    np.testing.assert_array_equal(decoded(first), [10, 12, 14.5])
    np.testing.assert_array_equal(decoded(next_shard), [10, 11, 12.25])


def test_equivalent_declared_encodings_across_formats(tmp_path):
    first = write_shard(
        tmp_path / 'ref.nc',
        fmt='NETCDF3_CLASSIC',
        fill=-99,
        data=(-99, -98, 4, 20),
        attrs={
            'scale_factor': np.float32(0.5),
            'valid_range': np.array([0, 10], dtype='i2'),
            'missing_value': np.array([-98, -99, -98], dtype='i2'),
        },
    )
    second = write_shard(
        tmp_path / 'next.nc',
        fill=-99,
        data=(-99, -98, 4, 20),
        attrs={
            '_Unsigned': 'false',
            'scale_factor': np.float32(0.5),
            'add_offset': np.float32(0),
            'valid_min': np.int16(0),
            'valid_max': np.int16(10),
        },
    )
    result = audit([first, second])
    assert result.status == 'compatible'
    assert result.compared_variables == 1
    assert all(item.severity == 'note' for item in result.findings)
    np.testing.assert_array_equal(decoded(first).mask, [True, True, False, True])
    np.testing.assert_array_equal(decoded(second).mask, decoded(first).mask)
    np.testing.assert_array_equal(decoded(first).compressed(), decoded(second).compressed())


def test_same_numeric_scale_with_different_precision(tmp_path):
    first = write_shard(
        tmp_path / 'ref.nc',
        attrs={'scale_factor': np.float32(0.5), 'add_offset': np.float32(2**24)},
    )
    second = write_shard(
        tmp_path / 'next.nc',
        attrs={'scale_factor': np.float64(0.5), 'add_offset': np.float64(2**24)},
    )
    result = audit([first, second])
    assert result.status == 'conflict'
    assert [item.code for item in result.findings] == ['affine_precision']
    item = finding(result, 'affine_precision')
    assert item.reference['scale_factor']['dtype'] == 'float32'
    assert item.shard['scale_factor']['dtype'] == 'float64'
    assert decoded(first).dtype == np.dtype('f4')
    assert decoded(second).dtype == np.dtype('f8')
    assert float(decoded(first)[-1]) == 2**24 + 4
    assert float(decoded(second)[-1]) == 2**24 + 4.5


@pytest.mark.parametrize('fmt', ['NETCDF3_CLASSIC', 'NETCDF4'])
def test_unsigned_masks_and_inclusive_range(tmp_path, fmt):
    attrs = {
        '_Unsigned': 'true',
        'valid_range': np.array([0, -2], dtype='i2'),
        'scale_factor': np.float32(0.5),
        'missing_value': np.int16(-3),
    }
    first = write_shard(
        tmp_path / 'ref.nc', fmt=fmt, fill=-1, attrs=attrs, data=(-32767, -1, -3, -2, 0, 1)
    )
    second = write_shard(
        tmp_path / 'next.nc',
        fmt=fmt,
        fill=-1,
        attrs={**attrs, 'missing_value': np.int16(-4)},
        data=(-32767, -1, -3, -2, 0, 1),
    )
    report = audit([first, second])
    assert report.exit_code == 1
    assert finding(report, 'mask_codes').severity == 'conflict'
    np.testing.assert_array_equal(decoded(first).mask, [False, True, True, False, False, False])
    np.testing.assert_array_equal(decoded(first).compressed(), [16384.5, 32767, 0, 0.5])
    assert not decoded(second).mask[2]


def test_native_unsigned_and_signed_storage_not_interchangeable(tmp_path):
    first = write_shard(tmp_path / 'a.nc', dtype='u2')
    second = write_shard(tmp_path / 'b.nc', attrs={'_Unsigned': 'true'})
    result = audit([first, second])
    assert result.exit_code == 1
    assert finding(result, 'storage_dtype').severity == 'conflict'


def test_invalid_metadata_is_unverified_and_cli_is_machine_readable(tmp_path):
    first = write_shard(tmp_path / 'a.nc')
    second = write_shard(
        tmp_path / 'b.nc',
        attrs={
            'scale_factor': np.float32(np.nan),
            'valid_range': np.array([0, 10], dtype='i2'),
            'valid_min': np.int16(0),
        },
    )
    result = audit([first, second])
    assert result.status == 'unverified'
    assert len([f for f in result.findings if f.code == 'invalid_metadata']) == 2
    proc = subprocess.run(
        [sys.executable, '-m', 'cf_packing_audit', '--json', str(first), str(second)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)['status'] == 'unverified'
    assert not proc.stderr
    json.dumps(result.as_dict(), allow_nan=False)


def test_nan_sentinel_has_stable_json_and_explicit_nan_mask(tmp_path):
    attrs = {'missing_value': np.float32(np.nan)}
    first = write_shard(tmp_path / 'a.nc', dtype='f4', attrs=attrs, data=(np.nan, 2, 3))
    second = write_shard(tmp_path / 'b.nc', dtype='f4', data=(np.nan, 2, 3))
    result = audit([first, second])
    assert finding(result, 'mask_codes').reference['missing_value']['value'] == 'NaN'
    assert result.exit_code == 1
    assert decoded(first).mask[0]
    assert not np.ma.getmaskarray(decoded(second))[0]
    json.dumps(result.as_dict(), allow_nan=False)


def test_prefill_is_separate_from_declared_missing_rules(tmp_path):
    first = write_shard(tmp_path / 'a.nc')
    second = write_shard(tmp_path / 'b.nc', fill=False)
    report = audit([first, second])
    assert report.status == 'compatible'
    assert finding(report, 'prefill_policy').severity == 'note'
    with netCDF4.Dataset(first) as left, netCDF4.Dataset(second) as right:
        assert left['temperature'].get_fill_value() == -32767
        assert right['temperature'].get_fill_value() is None


def test_valid_bounds_change_and_requested_variable_can_be_nested(tmp_path):
    first = write_shard(tmp_path / 'a.nc', group='ocean', attrs={'valid_min': np.int16(0)})
    second = write_shard(tmp_path / 'b.nc', group='ocean', attrs={'valid_min': np.int16(1)})
    result = audit([first, second], variables=['ocean/temperature'])
    assert result.exit_code == 1
    assert finding(result, 'valid_bounds').variable == '/ocean/temperature'
    np.testing.assert_array_equal(decoded(second, '/ocean/temperature').mask, [True, False, False])


def test_native_uint64_metadata_remains_exact(tmp_path):
    first_code = 2**64 - 2
    second_code = 2**64 - 4
    first = write_shard(
        tmp_path / 'a.nc', dtype='u8', attrs={'missing_value': np.uint64(first_code)}
    )
    second = write_shard(
        tmp_path / 'b.nc', dtype='u8', attrs={'missing_value': np.uint64(second_code)}
    )
    item = finding(audit([first, second]), 'mask_codes')
    assert item.reference['missing_value']['value'] == first_code
    assert item.shard['missing_value']['value'] == second_code


def test_multiple_shards_compare_to_first_and_report_absent_fields(tmp_path):
    first = write_shard(tmp_path / 'a.nc')
    second = write_shard(tmp_path / 'b.nc', name='different')
    third = write_shard(tmp_path / 'c.nc', attrs={'add_offset': np.float32(1)})
    report = audit([first, second, third])
    assert report.status == 'conflict'
    assert report.compared_variables == 1
    assert {item.variable for item in report.findings if item.code == 'missing_variable'} == {
        '/temperature',
        '/different',
    }
    assert finding(report, 'add_offset').shard_file == str(third)
    assert audit([first, third], variables=['absent']).exit_code == 2


def test_header_reader_has_no_variable_payload_access(tmp_path, monkeypatch):
    path = write_shard(tmp_path / 'a.nc')
    checks = []
    open_dataset = netCDF4.Dataset

    class VariableProxy:
        def __init__(self, real):
            self.real = real

        def __getattr__(self, name):
            return getattr(self.real, name)

        def __getitem__(self, key):
            pytest.fail(f'payload was accessed for {self.real.name!r}')

    class HeaderProxy:
        def __init__(self, file_path, mode):
            checks.append((file_path, mode))
            self.real = open_dataset(file_path, mode)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.real.close()

        @property
        def data_model(self):
            return self.real.data_model

        @property
        def variables(self):
            return {name: VariableProxy(var) for name, var in self.real.variables.items()}

        @property
        def groups(self):
            return {}

    monkeypatch.setattr(netCDF4, 'Dataset', HeaderProxy)
    assert audit([path, path]).status == 'compatible'
    assert len(checks) == 2


def test_cli_json_file_error_and_api_rejects_single_input(tmp_path):
    first = write_shard(tmp_path / 'a.nc')
    with pytest.raises(ValueError, match='at least two'):
        audit([first])
    proc = subprocess.run(
        [
            sys.executable,
            '-m',
            'cf_packing_audit',
            '--json',
            str(first),
            str(tmp_path / 'absent.nc'),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert json.loads(proc.stdout)['status'] == 'error'


def test_netcdf4_vlen_strings_are_skipped_unless_selected(tmp_path):
    files = []
    for name in ('a.nc', 'b.nc'):
        path = write_shard(tmp_path / name)
        with netCDF4.Dataset(path, 'a') as root:
            root.createVariable('station_name', str, ())
        files.append(path)
    assert audit(files).status == 'compatible'
    result = audit(files, variables=['station_name'])
    assert result.exit_code == 2
    assert finding(result, 'unsupported_type').reference == 'str'


def test_byte_range_allows_a_wider_integer_attribute(tmp_path):
    attrs = {'_Unsigned': 'true'}
    left = write_shard(
        tmp_path / 'a.nc',
        fmt='NETCDF3_CLASSIC',
        dtype='i1',
        attrs={**attrs, 'valid_range': np.array([0, 255], dtype='i2')},
    )
    right = write_shard(
        tmp_path / 'b.nc',
        fmt='NETCDF3_CLASSIC',
        dtype='i1',
        attrs=attrs,
    )
    assert audit([left, right]).status == 'compatible'
