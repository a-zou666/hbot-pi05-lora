"""Run openpi's unchanged norm-statistics implementation with our get_config."""

import hashlib
import json
import os
import sys
from pathlib import Path

import hbot_pi05_config


BASE = Path(os.environ['HBOT_DATA_ROOT'], 'pi05')


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    config = hbot_pi05_config.get_config(hbot_pi05_config.CONFIG_NAME)
    norm_path = config.assets_dirs / config.data.repo_id / 'norm_stats.json'
    assert not norm_path.exists(), 'Norm statistics already exist; do not rerun'
    # The upstream CLI fixes its config import; supply our approved getter in memory.
    # Import the upstream file under its own module name so DataLoader spawn workers can
    # re-import it by name; a synthetic spec name is not importable in child processes.
    source = BASE / 'openpi/scripts/compute_norm_stats.py'
    sys.path.insert(0, str(source.parent))
    import compute_norm_stats as module
    assert Path(module.__file__).resolve() == source.resolve(), module.__file__
    module._config = hbot_pi05_config
    module.main(config.name)
    raw = norm_path.read_bytes()
    receipt = {'path': str(norm_path), 'sha256': hashlib.sha256(raw).hexdigest(),
               'implementation': str(source),
               'implementation_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'repo_id': config.data.repo_id, 'batch_size': config.batch_size,
               'num_workers': config.num_workers,
               'max_frames': None}
    (BASE / 'logs/norm_stats_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
