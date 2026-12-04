# G/M 250M local audit

Audit generated at repository HEAD `f70da819b48d1f5b82b706c6b353c05ce6a8bb00`.
No training or GPU job was started.

## Reconstructed shapes and parameters

- G ordinary GDN uses 24 layers, 8 heads, `dk=64`, `dv=128`, hidden size 1024, and reconstructed total parameters `374461184`.
- Recorded parameter claims are inconsistent across historical harnesses: G old FineWeb smoke `399724928`, StateMoE BF16 smoke `374288384`, and the source-based reconstruction `374461184`. The 250M summaries contain no parameter count, so the formal runs cannot be certified against one single exact total.
- M StateMoEMoM uses 16 experts, hard write Top-1, soft read Top-2, `dk=64`, `dv=128`, and state layout `[B,H,E,dk,dv]`.
- The committed M layer contributes `4235424` parameters per layer. A complete M model parameter total is not independently reconstructible from the recorded training harness because its model wrapper and full parameter manifest are absent.

## Training records

| run | GPU | global batch tokens | effective tokens | train CE | validation CE field | code SHA |
|---|---:|---:|---:|---:|---:|---|
| `gdn_340_250M_16gpu` | 16 | 65536 | 249036800 | 3.0923 | `missing` | `f45015b7` |
| `mom_340_250M_16gpu` | 16 | 65536 | 249036800 | 3.1364 | `missing` | `fcf47213` |
| `gdn_340_250M_formal_16gpu` | 16 | 131072 | 249954304 | 3.129 | `missing` | `f45015b7` |
| `mom_340_250M_formal_16gpu` | 16 | 131072 | 249954304 | 3.2052 | `missing` | `fcf47213` |

## SHA and validation findings

- G manifest SHA is `9b6a6c2ab388e6922125b6a97f5af29f8976339c`, while the formal 250M summary records `f45015b7`.
- M formal 250M records `fcf47213`. The current graph-mode/backward-compatible dispatch fix is `f70da819b48d1f5b82b706c6b353c05ce6a8bb00`.
- The repository contains no independent validation CE for these runs. The CSV values equal the sampled training CE and must not be treated as validation measurements.
- M1/M2 are absent as separate recorded configurations. The committed layer semantics are write Top-1 and read Top-2.

## Reproduction

```bash
python3 iteration/state_moe_gdn_round1/agent_gm/audit_250m.py \
  --json iteration/state_moe_gdn_round1/runs/gm_250m_audit/audit.json \
  --markdown iteration/state_moe_gdn_round1/runs/gm_250m_audit/AUDIT.md
```
