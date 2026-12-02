"""Create small test shards to reproduce the split-scale problem."""

import argparse
from pathlib import Path

import netCDF4
import numpy as np


def make_shard(path: Path, scale: float, storage_format: str) -> None:
    with netCDF4.Dataset(path, 'w', format=storage_format, clobber=False) as dataset:
        dataset.createDimension('time', 4)
        temp = dataset.createVariable('temperature', 'i2', ('time',), fill_value=-32767)
        temp.units = 'K'
        temp.scale_factor = np.float32(scale)
        temp.add_offset = np.float32(273.15)
        temp.valid_range = np.array([0, 1000], dtype='i2')
        temp.set_auto_maskandscale(False)
        temp[:] = np.array([0, 10, 30, -32767], dtype='i2')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, scale, fmt in (
        ('reference.nc', 0.5, 'NETCDF3_CLASSIC'),
        ('matching.nc', 0.5, 'NETCDF4'),
        ('different-scale.nc', 0.25, 'NETCDF4'),
    ):
        path = args.output / name
        make_shard(path, scale, fmt)
        print(path)


if __name__ == '__main__':
    main()
