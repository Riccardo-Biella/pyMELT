import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'))

from data_import import discover_data_files
from batch_params import RESOLUTION_REGISTRY
from batch_runner import BatchRunner, create_combinations, filter_target_samples, plot_decoupled_results, plot_params_effect_for_single_sample, print_sample_statistics

# ---------------------------------------------------------------------------
# Configuration — edit here to change what is analysed and plotted
# ---------------------------------------------------------------------------

MAIN_DIR   = "./Data/SimulatedSamples/"  # Folder of existing .dat files; select batch_data explicitly after preparation.
OUTPUT_DIR = "AnalysisResults"
PLOT_DIR = "Plots"

# Parameters to sweep over (must exist in batch_params.PARAM_DEFINITIONS or be 'name_file')
PARAMS_TO_STUDY = ['name_file', 'cutoff', 'binning']
#PARAMS_TO_STUDY = ['name_file', 'Ntau', 'cutoff', 'cutoff_chi2', 'entweight_start', 'entweight_end', 'binning']

# Sample names as they appear in the filenames; an empty list analyses every discovered file
TARGET_SAMPLES = ['SAMPLE-A', 'SAMPLE-B', 'SAMPLE-C', 'SAMPLE-D']

# ---------------------------------------------------------------------------
# Discover data files and map each to its resolution function
# ---------------------------------------------------------------------------

discovered_files, discovery_res_map = discover_data_files(MAIN_DIR)

file_resolution_map, valid_files = {}, []
for filename in discovered_files:
    key = discovery_res_map[filename]
    if key in RESOLUTION_REGISTRY:
        file_resolution_map[filename] = RESOLUTION_REGISTRY[key]
        valid_files.append(filename)
    else:
        print(f"Warning: Skipping {filename}. '{key}' is not in RESOLUTION_REGISTRY.")

name_file_list = filter_target_samples(valid_files, TARGET_SAMPLES)
if not name_file_list:
    sys.exit("No valid files found for the target selection. Exiting.")

# ---------------------------------------------------------------------------
# Build parameter combinations
# ---------------------------------------------------------------------------

combinations = create_combinations(
    PARAMS_TO_STUDY,
    extra_definitions={'name_file': (name_file_list, 'categorical', str)},
)

# ---------------------------------------------------------------------------
# Run analysis and save results
# ---------------------------------------------------------------------------

runner = BatchRunner(MAIN_DIR, file_resolution_map, OUTPUT_DIR)
total = len(combinations)
CONFIRM_TIMEOUT = 30
print(f"Total combinations to process: {total}")
print(f"Press Enter to start, Ctrl+C to abort (auto-starting in {CONFIRM_TIMEOUT}s)...")
confirmed = False
if os.name == 'nt':
    import msvcrt
    start = time.time()
    while time.time() - start < CONFIRM_TIMEOUT:
        if msvcrt.kbhit() and msvcrt.getwche() in ('\r', '\n'):
            print()
            confirmed = True
            break
        time.sleep(0.05)
else:
    import select
    if select.select([sys.stdin], [], [], CONFIRM_TIMEOUT)[0]:
        sys.stdin.readline()
        confirmed = True
if not confirmed:
    print("\nNo input received — starting automatically.")
all_results = []
for i, params in enumerate(combinations, start=1):
    if runner.already_computed(params):
        result = runner.load_one(params)
        print(f"[{i}/{total}] Loaded from cache ({i/total:.0%})")
    else:
        result = runner.run(params)
        if result is not None:
            runner.save(params, result)
        print(f"[{i}/{total}] Done ({i/total:.0%})")
    if result is not None:
        all_results.append({'params': params, 'tau': result[0], 'lt': result[1], 'lt_maxEnt': result[2]})

print("Batch analysis complete. Results saved to", OUTPUT_DIR)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

