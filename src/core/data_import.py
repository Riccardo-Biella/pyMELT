"""Read-only discovery of existing spectra, independent of MELT_preparer."""

import re
from decimal import Decimal
from pathlib import Path


_ENERGY = re.compile(r"(?:^|_)(\d+(?:\.\d+)?)kev(?=_|$)", re.IGNORECASE)


def energy_from_filename(filename: str) -> str:
    """Return a normalized energy label for raw or prepared filenames."""
    match = _ENERGY.search(Path(filename).stem)
    if match is None:
        return ""
    value = format(Decimal(match.group(1)), "f")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return f"{value}keV"


def sample_from_filename(filename: str) -> str:
    """Extract the sample from [run_]sample_energy[_suffix].dat."""
    stem = Path(filename).stem
    match = _ENERGY.search(stem)
    if match is None:
        return stem.split("_")[0]
    sample = stem[:match.start()]
    parts = sample.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        sample = parts[1]
    return sample or stem


def discover_data_files(directory: str):
    """List existing .dat files and inferred resolution keys without writing.

    Filenames are relative to directory, including subdirectories when needed.
    Generated batch_data subfolders are skipped; select batch_data itself to
    analyze prepared files. Unknown energy labels leave the resolution key empty
    so callers can assign one explicitly.
    """
    root = Path(directory).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {directory}")

    filenames = []
    resolution_map = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() != ".dat" or not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part.lower() == "batch_data" for part in relative.parts[:-1]):
            continue
        # Do not follow a file symlink outside the selected input directory.
        if not path.resolve().is_relative_to(root):
            continue
        name = relative.as_posix()
        energy = energy_from_filename(name)
        filenames.append(name)
        resolution_map[name] = f"RESOLUTION_{energy}" if energy else ""

    return filenames, resolution_map
