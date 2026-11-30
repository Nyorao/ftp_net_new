import tempfile
import unittest
from pathlib import Path

from utils.runtime import parse_config, resolve_num_classes

YAML = "root_path: /data/a\ndataset: spider\nbase_lr: 0.0001\nseed: 42\nis_save: true\n"


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tmp.name) / "cfg.yaml")
        Path(self.path).write_text(YAML)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loads_yaml_without_overrides(self):
        cfg, _ = parse_config(argv=["--config", self.path])
        self.assertEqual(cfg.root_path, "/data/a")
        self.assertEqual(cfg.seed, 42)

    def test_opts_override_existing_keys_with_types(self):
        cfg, _ = parse_config(argv=["--config", self.path, "--opts", "root_path", "/data/b", "seed", "7",
                                    "base_lr", "0.001", "is_save", "False"])
        self.assertEqual((cfg.root_path, cfg.seed, cfg.base_lr, cfg.is_save), ("/data/b", 7, 0.001, False))

    def test_opts_reject_unknown_key(self):
        with self.assertRaises(AssertionError):
            parse_config(argv=["--config", self.path, "--opts", "no_such_key", "1"])

    def test_extra_arguments_are_returned(self):
        _, cli = parse_config(argv=["--config", self.path, "--max_visual", "3"],
                              add_arguments=lambda p: p.add_argument("--max_visual", type=int, default=10))
        self.assertEqual(cli.max_visual, 3)

    def test_num_classes(self):
        cfg, _ = parse_config(argv=["--config", self.path])
        self.assertEqual(resolve_num_classes(cfg), 20)
        cfg.dataset = "other"
        with self.assertRaises(ValueError):
            resolve_num_classes(cfg)


if __name__ == "__main__":
    unittest.main()
