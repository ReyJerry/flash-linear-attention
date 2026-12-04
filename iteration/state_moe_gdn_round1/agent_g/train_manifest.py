# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Create a reproducible manifest for the ordinary GDN BF16 training harness."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _git_value(root: Path, command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _git_metadata(root: Path) -> dict[str, Any]:
    status = _git_value(root, ['git', 'status', '--porcelain'])
    return {
        'code_sha': _git_value(root, ['git', 'rev-parse', 'HEAD']),
        'git_branch': _git_value(root, ['git', 'rev-parse', '--abbrev-ref', 'HEAD']),
        'git_dirty': bool(status),
    }


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        config = json.load(handle)
    for key in ('experiment_id', 'model', 'precision', 'seed', 'data', 'training'):
        if key not in config:
            raise ValueError(f'config is missing required field {key!r}')
    required_model_fields = ('hidden_size', 'num_hidden_layers', 'num_heads', 'head_dim', 'expand_v', 'vocab_size')
    missing_model_fields = [field for field in required_model_fields if field not in config['model']]
    if missing_model_fields:
        raise ValueError(f'config.model is missing required fields: {missing_model_fields}')
    if config['precision'].get('training') != 'bf16-mixed':
        raise ValueError('the Agent G training manifest requires precision.training == "bf16-mixed"')
    if not config['data'].get('root_env_var'):
        raise ValueError('config.data.root_env_var must be set')
    if config['training'].get('schedule_tokens', 0) <= 0:
        raise ValueError('config.training.schedule_tokens must be positive')
    return config


def build_manifest(
    config_path: Path,
    *,
    data_root: str | None = None,
    seed: int | None = None,
    target_tokens: int | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    root = (repo_root or _repo_root()).resolve()
    config = _load_config(config_path)
    data_config = dict(config['data'])
    data_env_var = data_config['root_env_var']
    resolved_root = data_root or os.environ.get(data_env_var) or data_config.get('default_root')
    if not resolved_root:
        raise ValueError(f'no data root was provided and ${data_env_var} is unset')
    training = dict(config['training'])
    if target_tokens is not None:
        if target_tokens <= 0:
            raise ValueError('--tokens must be positive')
        training['target_tokens'] = target_tokens
    else:
        training['target_tokens'] = training.get('schedule_tokens')
    manifest = {
        'manifest_schema_version': 1,
        'experiment_id': config['experiment_id'],
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        **_git_metadata(root),
        'config_path': _relative_path(config_path, root),
        'architecture': config.get('architecture', 'ordinary_gdn'),
        'model_api': config.get('model_api'),
        'operator_api': config.get('operator_api'),
        'model': config['model'],
        'precision': config['precision'],
        'seed': config['seed'] if seed is None else seed,
        'data': {
            **data_config,
            'resolved_root': resolved_root,
            'resolved_from_env': data_root is None and data_env_var in os.environ,
        },
        'training': training,
    }
    return manifest


def _parser() -> argparse.ArgumentParser:
    default_config = Path(__file__).with_name('gdn_340m_bf16_config.json')
    parser = argparse.ArgumentParser(description='Write the Agent G ordinary GDN BF16 training manifest.')
    parser.add_argument('--config', type=Path, default=default_config)
    parser.add_argument('--output', type=Path, help='write JSON to this path instead of stdout')
    parser.add_argument('--data-root', help='override the path resolved from the configured environment variable')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--tokens', type=int, help='override the target training token count')
    parser.add_argument('--repo-root', type=Path, default=_repo_root())
    parser.add_argument('--require-clean', action='store_true')
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    manifest = build_manifest(
        args.config,
        data_root=args.data_root,
        seed=args.seed,
        target_tokens=args.tokens,
        repo_root=args.repo_root,
    )
    if args.require_clean and manifest['git_dirty']:
        raise RuntimeError('the repository is dirty, so the manifest is not reproducible')
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + '\n'
    if args.output is None:
        print(rendered, end='')
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding='utf-8')
    print(rendered, end='')


if __name__ == '__main__':
    main()
