"""Optional standalone preprocessing: sum raw runs into batch_data/."""

import argparse
import random
from itertools import zip_longest
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional

import shutil

def sum_positron_files(file_paths: List[str], output_path: str, add_bg: Optional[str] = None) -> None:
    """
    Sums integer data from multiple files line-by-line using memory-efficient streaming.
    
    Args:
        file_paths: List of paths to input files.
        output_path: Path where the summed data will be saved.
        add_bg: 'const' (adds 1) or 'uniform' (adds random noise, avg=1).
    
    Raises:
        ValueError: If add_bg is provided but not recognized.
    """
    if not file_paths:
        return # Exit early if the list is empty
        
    if add_bg and add_bg not in ['const', 'uniform']:
        raise ValueError(f"Invalid add_bg value: '{add_bg}'. Expected 'const' or 'uniform'.")

    # Fast-path for single files: copy directly if no background processing is needed
    if len(file_paths) == 1 and not add_bg:
        shutil.copy2(file_paths[0], output_path)
        return

    # ExitStack allows us to manage a variable number of file contexts safely
    with ExitStack() as stack:
        # Open all input files
        files = [stack.enter_context(open(path, 'r')) for path in file_paths]
        
        # Open output file
        f_out = stack.enter_context(open(output_path, 'w'))

        # 1. Handle Headers
        # Read the first line from every file to advance the cursor
        headers = [f.readline().strip() for f in files]
        
        # Write the header from the first file to the output
        if headers:
            f_out.write(f"{headers[0]}\n")

        # 2. Stream, Sum, and Process Data
        # zip_longest yields lines from all files simultaneously
        for lines in zip_longest(*files, fillvalue="0"):
            # Parse integers, defaulting to 0 for empty lines/fillvalues
            row_sum = sum(int(line.strip()) if line.strip() else 0 for line in lines)

            # 3. Apply Background Logic
            final_val = row_sum
            
            if add_bg == 'const':
                final_val += 1
            elif add_bg == 'uniform':
                # Uniform(0, 2) has a mean of 1. Round to keep integer format.
                noise = random.uniform(0, 2)
                final_val = round(final_val + noise)

            f_out.write(f"{final_val}\n")


def prepare_batch_data(main_directory: str, add_bg: Optional[str] = None):
    """Sum raw {run}_{sample}_{energy}[_suffix].dat files into batch_data/.

    Preparation is only performed when explicitly called. add_bg applies the
    same optional per-channel background as sum_positron_files to each output.
    Existing outputs are overwritten; unrelated files are retained.
    """
    main_path = Path(main_directory).expanduser().resolve(strict=True)
    if not main_path.is_dir():
        raise NotADirectoryError(f"Not a folder: {main_directory}")
    if add_bg is not None and add_bg not in ("const", "uniform"):
        raise ValueError(f"Invalid add_bg value: '{add_bg}'. Expected 'const' or 'uniform'.")
    batch_dir = main_path / "batch_data"
    
    batch_dir.mkdir(parents=True, exist_ok=True)
    
    new_filenames = []
    resolution_dict = {}
    grouped_files = {}

    for file_path in sorted(main_path.rglob("*")):
        if file_path.suffix.lower() != ".dat" or not file_path.is_file():
            continue
        # Never feed previously prepared outputs back into the sum.
        if any(part.lower() == "batch_data" for part in file_path.relative_to(main_path).parts[:-1]):
            continue
            
        parts = file_path.stem.split('_')
        
        if len(parts) < 3:
            print(f"Error: File '{file_path.name}' is too short to parse. Skipping.")
            continue
            
        sample_name = parts[1]
        energy_kev = parts[2] 
        
        # Consistent naming for the output file
        new_filename = f"{sample_name}_{energy_kev}.dat"
        
        if new_filename not in grouped_files:
            grouped_files[new_filename] = {
                "paths": [],
                "energy_kev": energy_kev
            }
        
        grouped_files[new_filename]["paths"].append(str(file_path))
        
    for new_filename, data in grouped_files.items():
        output_path = str(batch_dir / new_filename)
        sum_positron_files(data["paths"], output_path, add_bg=add_bg)
        new_filenames.append(new_filename)
        resolution_dict[new_filename] = f"RESOLUTION_{data['energy_kev']}"
        
    return new_filenames, resolution_dict

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="Folder containing raw .dat files (searched recursively).")
    parser.add_argument(
        "--add-bg", choices=("const", "uniform"),
        help="Add 1 count per channel, or rounded uniform noise with mean 1, after summing.",
    )
    args = parser.parse_args(argv)
    try:
        filenames, _ = prepare_batch_data(args.folder, add_bg=args.add_bg)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Prepared {len(filenames)} file(s) in {Path(args.folder).resolve() / 'batch_data'}")
    for filename in filenames:
        print(filename)


if __name__ == "__main__":
    main()
