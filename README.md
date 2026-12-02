# CF Packing Audit

Check NetCDF shards before concatenating their encoded values under one file's metadata. If one shard stores temperature at 0.25 K per code and the reference uses 0.5 K per code, both files can decode correctly on their own. Copying the second shard's raw codes into an output that retains the reference's scale changes the temperatures. NCO documents this constraint for [ncrcat](https://nco.sourceforge.net/nco.pdf#page=336).

CF Packing Audit compares the headers of local NetCDF3 and NetCDF4 files. It reports the variable path, exact metadata and dtype on each side, and which aspect of decoding differs. A conflict indicates a possible change under the declared decoding model. The audit reads headers only, so the occurrence of an affected code remains unverified.

## Install and run

Download the wheel from the [v0.1.0 release](https://github.com/go165/cf-packing-audit/releases/tag/v0.1.0) and install with Python 3.11 or newer.

~~~sh
python -m pip install cf_packing_audit-0.1.0-py3-none-any.whl
cf-packing-audit reference.nc january.nc february.nc
cf-packing-audit --json --variable /ocean/temperature reference.nc january.nc
~~~

The first file is the reference for every comparison. By default the audit checks primitive numeric variables and variables carrying packing attributes. Use repeated `--variable` options to limit the audit, with either `temperature` or `/group/temperature` paths.

| Exit | Status | Meaning |
| --- | --- | --- |
| 0 | `compatible` | The audited declared rules agree. Prefill notes can still appear. |
| 1 | `conflict` | At least one difference can affect a raw concatenation under the audited rules. |
| 2 | `unverified` or `error` | Without a known conflict, some selected metadata is invalid, absent, unsupported, or no variables were comparable. File and usage errors also use 2. |

With `--json`, completed scans return schema version 1, a status, a count of compared variable pairs, and findings. A finding has severity `conflict`, `unverified`, or `note`, plus the paired file and variable path. Attribute details contain the value and dtype. NaN and infinities are strings. Large integers remain exact in the emitted text, so use a JSON parser that preserves integer precision when auditing 64-bit storage. File errors and an incorrect file count return JSON with `status: "error"`. Argument syntax errors follow argparse conventions.

## Reproduce with synthetic data

From the source checkout or unpacked source archive, create three small shards.

~~~sh
python examples/make_shards.py demo-shards
cf-packing-audit --json demo-shards/reference.nc demo-shards/matching.nc
cf-packing-audit --json demo-shards/reference.nc demo-shards/different-scale.nc
~~~

The first comparison exits 0. The second exits 1 and reports `scale_factor` as `float32` with values 0.5 and 0.25. Both files store raw code 10. The reference decodes it to approximately 278.15 K, while the second file decodes it to 275.65 K. The files contain one explicit fill code as well. Run `python examples/smoke.py` for machine-readable assertions against the installed package.

## Python API

~~~python
from cf_packing_audit import audit

report = audit(
    ["reference.nc", "january.nc", "february.nc"],
    variables=["/ocean/temperature"],
)
for item in report.findings:
    print(item.severity, item.code, item.variable, item.shard_file)
~~~

`AuditReport` provides `status`, `exit_code`, `findings`, and `as_dict()`. Invalid invocation or unreadable input raises an exception. The audit opens data files read-only.

## Decoding model

- Compare primitive stored numerical type by kind and width. NetCDF handles endianness when exposing raw values. Native unsigned storage and signed storage marked `_Unsigned=true` can decode to similar numbers, but reusing one raw dtype for both may change the codes.
- Interpret the supported `_Unsigned` convention for signed integers before applying raw-domain rules. Read an explicit `_FillValue` or `missing_value` (including vector codes) as missing. Inclusive `valid_range` and the equivalent split bounds both mark out-of-range codes as missing. Ordering and duplicates in missing codes do not matter. A sentinel already outside the explicit bounds is redundant.
- Apply `scale_factor * raw + add_offset` to valid codes. A missing factor or offset defaults to 1 or 0 at the precision of the other coefficient. Declared float32 and float64 precision are distinguished because rounding or decoded dtype can differ. Coefficients must be finite, scalar, and use matching floating types when both are supplied. A zero factor makes a packing contract noninvertible and is reported as unverified.
- Inspect the storage prefill metadata separately. A reader may mask a default sentinel even when prefill is disabled. NetCDF3 does not persist the prefill setting. Differences in the reported policy are notes. Decoder-specific implicit fill or valid ranges, written versus unwritten cells, time/calendar interpretation, unit conversion, file layout, and data alignment are outside this check.
- An unsupported selected type, an absent selected variable, or ambiguous declared metadata yields an unverified finding. Type and attribute checks here cover this comparison model. For formal CF conformance, use a validator such as the [IOOS Compliance Checker](https://ioos.github.io/compliance-checker/).

The model follows [CF Packed Data](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.13/cf-conventions.html#packed-data) and [Unidata's attribute conventions](https://docs.unidata.ucar.edu/netcdf-c/current/attribute_conventions.html). The [netCDF4-python documentation](https://unidata.github.io/netcdf4-python/) describes `_Unsigned` and prefill behavior. Separate library decoders can apply additional conventions.

## Development

~~~sh
python -m pip install ".[dev]"
python -m pytest
python -m ruff check src tests examples
python -m ruff format --check src tests examples
python -m build
python -m twine check dist/*
~~~

The test suite writes real NetCDF3 and NetCDF4 files and independently decodes sample arrays with netCDF4-python. A GitHub Actions matrix for Ubuntu and Windows with Python 3.11 and 3.13 is provided in `ci/github-actions.yml`. Place a copy in `.github/workflows/` to enable it.

MIT license. OpenAI Codex assisted with design, code, verification, and documentation.
