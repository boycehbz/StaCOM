"""Build missing inputs for contact or motion training in the active dataset."""
import argparse
import fcntl
import json
import subprocess
import sys

from mix.paths import DATA_FOLDER, ROOT, halpe_regressor_path, source_environment


def prepare_contacts(data, lock):
    core = data / 'smplx/core4d/contacts_10cm'
    omomo = data / 'smplx/omomo_smplx_corrected_120'
    labels = data / 'smplx/cache_corrected_5cm'

    def run(module):
        print(f'Preparing {module} in {data}', flush=True)
        subprocess.run([sys.executable, '-u', '-m', module], cwd=ROOT, env=source_environment(),
                       check=True, pass_fds=(lock.fileno(),))

    core_files = [core/'conversion_manifest.json', core/'contacts/cache_manifest.json', core/'status.json']
    if not all(p.is_file() for p in core_files) or json.loads((core/'status.json').read_text())['status'] != 'complete':
        run('preprocessing.core4d.unpack_repaired')
        run('preprocessing.core4d.compute_contacts')
    if not all((omomo/name).is_file() for name in ('conversion_metadata.json', 'annot/train.pkl', 'annot/test.pkl')):
        run('preprocessing.omomo.convert_smplx')
    if not all((labels/name).is_file() for name in ('summary.json', 'train/summary.json', 'test/summary.json')):
        run('preprocessing.omomo.compute_contacts')


def prepare_windows(data):
    core = data/'motion/core4d'
    ground = core/'ground_windows'
    assets = core/'supervision/assets'
    required = [ground/(split+ext) for split in ('train', 'calibration') for ext in ('.pt', '.json')]
    required.extend(assets/name for name in ('mean_523.npy', 'std_523.npy', 'posture_prior.npz',
                                              'amp_statistics.npz', 'double_train_gait_templates.pt'))
    if not all(p.is_file() for p in required):
        from preprocessing.core4d.motion_windows import build
        build()

    omomo = data/'motion/omomo'
    if not all((omomo/subdir/'manifest.json').is_file() for subdir in ('windows', 'collision_geometry')):
        from preprocessing.omomo.windows import build_windows
        build_windows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contacts', 'windows'))
    args = parser.parse_args()
    for path in (DATA_FOLDER / 'SMPLX_NEUTRAL.pkl', halpe_regressor_path()):
        if not path.is_file():
            raise FileNotFoundError(path)

    with (DATA_FOLDER / '.training-preparation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.phase == 'contacts':
            prepare_contacts(DATA_FOLDER, lock)
        else:
            prepare_windows(DATA_FOLDER)
    print(f'Training {args.phase} ready in {DATA_FOLDER}', flush=True)


if __name__ == '__main__':
    main()
