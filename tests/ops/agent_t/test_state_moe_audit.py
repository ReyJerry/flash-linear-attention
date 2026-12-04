# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
AUDIT_PATH = ROOT / 'iteration/state_moe_gdn_round1/agent_t/audit_state_moe.py'


def _load_audit_module():
    spec = importlib.util.spec_from_file_location('agent_t_state_moe_audit', AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dread_weight_has_head_and_value_tile_collisions():
    audit = _load_audit_module()
    writer_count, destination_count, contributions = audit._collision_evidence()
    assert writer_count == 16
    assert destination_count == 1
    assert sum(contributions) != max(contributions)


def test_current_source_exposes_the_read_weight_race():
    audit = _load_audit_module()
    findings = '\n'.join(audit.collect_findings())
    assert 'dread_weight has no head/value-tile partial dimensions' in findings
    assert 'write address omits head and value-tile strides' in findings
    assert 'without an atomic reduction' in findings


def test_current_layer_has_router_and_short_conv_audit_findings():
    audit = _load_audit_module()
    findings = '\n'.join(audit.collect_findings())
    assert 'Write Top-1 is hard argmax' in findings
    assert 'q/k short convolutions are sized from hidden_size' in findings


def test_current_backward_is_not_bf16_formal_path():
    audit = _load_audit_module()
    findings = '\n'.join(audit.collect_findings())
    assert 'backward uses FP64 state' in findings
