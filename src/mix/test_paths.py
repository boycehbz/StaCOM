from pathlib import Path
import unittest
from unittest.mock import patch

from mix import paths


class PreparedDatasetPathTests(unittest.TestCase):
    def test_checkpoint_paths_follow_the_moved_data_directory(self):
        model = Path('data/SMPLX_NEUTRAL.pkl')
        expected = str(paths.DATA_FOLDER / model.relative_to('data'))
        for path in (model, paths.SOURCE_ROOT / model, paths.ROOT / model):
            with self.subTest(path=path):
                self.assertEqual(paths.rebase(str(path)), expected)

    def test_config_paths_follow_the_source_tree(self):
        config = Path('configs/motion_base.json')
        for path in (paths.ROOT / config, paths.SOURCE_ROOT / config, Path('@repo') / config):
            with self.subTest(path=path):
                self.assertEqual(paths.rebase(str(path)), str(paths.SOURCE_ROOT / config))

    def test_archived_mesh_keys_follow_the_selected_dataset(self):
        root = Path('/new/dataset')
        with patch.object(paths, 'DATA_FOLDER', root):
            record = {'/old/export/smplx_gt_experiment/omomo_smplx_corrected_120/mesh/a.obj':
                      '/old/export/smplx_gt_experiment/double/core4d_repaired_contact10_metric_v2/mesh/b.obj'}
            self.assertEqual(paths.rebase(record), {
                str(root/'smplx/omomo_smplx_corrected_120/mesh/a.obj'):
                str(root/'smplx/core4d/contacts_10cm/mesh/b.obj')})
            unrelated = '/old/export/smplx_gt_experiment_backup/mesh/a.obj'
            self.assertEqual(paths.rebase(unrelated), unrelated)
