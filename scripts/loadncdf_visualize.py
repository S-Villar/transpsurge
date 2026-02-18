from transpai.explorer import search_transp_archive
import netCDF4

shot = 142301
run_id = "D46"
base_path = "/p/transparch/result/NSTX"

# Locate the CDF path
info = search_transp_archive(shot, run_id=run_id, base_path=base_path, verbosity=0)
cdf_path = info[run_id]["files"]["CDF"]

def _print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "NA"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


def _format_dims(var) -> str:
    if not getattr(var, "dimensions", None):
        return "-"
    return ", ".join(var.dimensions)


# Open and inspect
nc = netCDF4.Dataset(cdf_path, "r")
_print_header("TRANSP CDF Overview")
print(f"Shot/Run : {shot}{run_id}")
print(f"CDF file : {cdf_path}")
try:
    file_size = _format_bytes(getattr(nc, "file_size", None))
    print(f"Size     : {file_size}")
except Exception:
    pass

_print_header("Dimensions")
for name, dim in nc.dimensions.items():
    print(f"{name:>10s} : {len(dim)}")

_print_header("Variables (first 20)")
var_names = list(nc.variables.keys())
for name in var_names[:20]:
    var = nc.variables[name]
    shape = "x".join(str(s) for s in var.shape) if var.shape else "-"
    print(f"{name:>16s} : {shape:<14s} | dims: {_format_dims(var)}")
if len(var_names) > 20:
    print(f"... ({len(var_names) - 20} more variables)")

_print_header("PSIRZ Summary")
psirz_var = nc.variables.get("PSIRZ")
if psirz_var is None:
    raise RuntimeError("PSIRZ variable not found in CDF file.")

if psirz_var.ndim == 3:
    psirz = psirz_var[0, :, :]
elif psirz_var.ndim == 2:
    psirz = psirz_var[:, :]
else:
    psirz = psirz_var[:]
    rgrid_var = nc.variables.get("RGRID")
    zgrid_var = nc.variables.get("ZGRID")
    if rgrid_var is not None and zgrid_var is not None:
        nr = len(rgrid_var)
        nz = len(zgrid_var)
        if nr * nz == psirz.size:
            psirz = psirz.reshape((nz, nr))

time = nc.variables["TIME"][0] if "TIME" in nc.variables else None
print(f"TIME[0]  : {time}")
print(f"PSIRZ    : shape={psirz.shape} | ndim={psirz_var.ndim}")

nc.close()