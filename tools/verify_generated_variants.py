#!/usr/bin/env python3
"""Static validation of the four generated observation configurations.

No TensorFlow, PettingZoo, or Gymnasium import is required for these checks.
This is not a gameplay simulation or an evaluation of trained policies.
"""
import ast
import hashlib
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'M0': 115, 'M1': 172, 'M2a': 380, 'M2b': 184}
EXPECTED = {'Final_Model.py', 'hearts_env.py', 'model_config.py'}
checks = {'Final_Model.py': set(), 'hearts_env.py': set()}
for model, dim in MODELS.items():
    directory = ROOT / 'experiments' / 'generated' / model
    missing = [name for name in EXPECTED if not (directory/name).is_file()]
    if missing:
        raise SystemExit(f'{model}: Missing files: {missing}')
    config = runpy.run_path(str(directory/'model_config.py'))
    assert config['MODEL_VARIANT'] == model, f'{model}: wrong configured variant'
    assert config['OBS_DIM'] == dim, f'{model}: wrong dimension'
    assert model.lower() in config['SAVE_PATH_POLICY'].lower(), f'{model}: policy save path ambiguous'
    assert model.lower() in config['SAVE_PATH_VALUE'].lower(), f'{model}: value save path ambiguous'
    for name in checks:
        code = (directory / name).read_text(encoding='utf-8')
        ast.parse(code, filename=str(directory/name))
        checks[name].add(hashlib.sha256(code.encode('utf-8')).hexdigest())
    env_text = (directory/'hearts_env.py').read_text(encoding='utf-8')
    assert 'MODEL_VARIANT in ("M1", "M2a", "M2b")' in env_text
    assert 'MODEL_VARIANT == "M2a"' in env_text
    assert 'MODEL_VARIANT == "M2b"' in env_text
    assert 'self.obs_len = OBS_DIM' in env_text
    print(f'{model}: config OK ({dim} features), Python syntax OK')
for name, digests in checks.items():
    if len(digests) != 1:
        raise SystemExit(f'{name}: training or environment source differs among variants')
print('All four generated variants share identical model/environment code. Only configuration differs.')
print('NOTE: Full runtime dependencies and gameplay were NOT tested by this script.')
