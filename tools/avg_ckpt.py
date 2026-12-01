"""Merge g6/8000 and G7/10000 into an averaged checkpoint (v2, einsum-correct).

Method (per supervisor ruling 11-10 revision):
  - For each LoRA layer, fold LoRA into its base weight first: W + scale * delta.
  - scaling_value = alpha / rank; both variants use rank == alpha (16/16 and
    32/32), so scaling_value == 1.0 everywhere.
  - For Einsum attention layers the LoRA forward is
        lora = einsum(eqn_a, x, w_a)
        lora = einsum(eqn_b, lora, w_b)
    with eqn_a / eqn_b derived by lora.Einsum._make_lora_eqns. The equivalent
    weight correction delta is the contraction of w_a and w_b over the rank
    axis L plus any summed head axis. For out_einsum ("BTNH,NHD->BTD") the
    head axis N is summed in BOTH steps, so
        delta[n,h,d] = sum_l A[n,h,l] * (sum_n B[n,l,d])
    i.e. B's head axis must be summed independently -- NOT a per-head A[n]@B[n].
  - For FeedForward layers (gating_einsum / linear) the forward is
        dot(dot(x, lora_a), lora_b)
    so only the rank axis is contracted: delta = lora_a @ lora_b.
  - The two folded checkpoints are averaged element-wise; LoRA B is zeroed so
    the existing inference chain loads it unchanged; norm stats come from g6.

Einsum equations used by PaliGemma (num_kv_heads == 1, so no qkv_einsum):
  q_einsum         "BTD,NDH->BTNH"
  kv_einsum        "BSD,2KDH->2BSKH"
  attn_vec_einsum  "BTNH,NHD->BTD"   (out projection; the summed-head case)
"""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import jax.numpy as jnp
from flax import traverse_util
import orbax.checkpoint as ocp
import openpi.models.model as _model

BASE = Path(os.environ['HBOT_DATA_ROOT'], 'pi05')
G6 = BASE / 'openpi/checkpoints/pi05_g6_cont/bs32/8000'
G7 = BASE / 'openpi/checkpoints/pi05_g7_cont/bs32/10000'
OUT = BASE / 'openpi/checkpoints/avg_g6_8000_g7_10000_v2/bs32/10000'

# scaling_value = alpha / rank = 1.0 for both variants (rank == alpha).
SCALE = 1.0

EINSUM_EQNS = {
    'q_einsum': 'BTD,NDH->BTNH',
    'kv_einsum': 'BSD,2KDH->2BSKH',
    'attn_vec_einsum': 'BTNH,NHD->BTD',
}


def make_lora_eqns(eqn, axes=(-2, -1), label='L'):
    """Mirror of lora.Einsum._make_lora_eqns."""
    lhs, rhs, out = re.match(r'(.*),(.*)->(.*)', eqn).groups()
    a_label, b_label = (rhs[x] for x in axes)
    a_rhs = rhs.replace(b_label, label)
    a_out = out.replace(b_label, label)
    eqn_a = f'{lhs},{a_rhs}->{a_out}'
    b_rhs = rhs.replace(a_label, label)
    eqn_b = f'{a_out},{b_rhs}->{out}'
    return eqn_a, eqn_b


def layer_eqn(name):
    """Return the einsum eqn for an Einsum attn layer name, else None.

    name is e.g. 'q_einsum', 'q_einsum_1', 'attn_vec_einsum', ... For
    FeedForward layers ('gating_einsum', 'linear') this returns None.
    """
    base = name[:-2] if name.endswith('_1') else name
    return EINSUM_EQNS.get(base)


def einsum_lora_delta(eqn, a, b):
    """Effective LoRA weight correction for an Einsum layer.

    The LoRA forward is einsum(eqn_b, einsum(eqn_a, x, a), b); delta is the
    tensor such that einsum(eqn, x, delta) == LoRA(x). a/b carry a leading
    batch/depth axis handled via ellipsis.
    """
    lhs, rhs, out = re.match(r'(.*),(.*)->(.*)', eqn).groups()
    a_label, b_label = rhs[-2], rhs[-1]
    a_rhs = rhs.replace(b_label, 'L')   # w_a axes
    b_rhs = rhs.replace(a_label, 'L')   # w_b axes
    # A summed leading axis (in lhs but not out) is summed independently on
    # the a and b sides; relabel b's copy so it is not contracted with a's.
    b_list = list(b_rhs)
    used = set(lhs + rhs + out + 'L')
    for i, c in enumerate(rhs[:-2]):
        if c in lhs and c not in out:
            fresh = next(ch for ch in 'XYZQWUVRM' if ch not in used)
            used.add(fresh)
            b_list[i] = fresh
    b_rhs = ''.join(b_list)
    return jnp.einsum(f'...{a_rhs},...{b_rhs}->...{rhs}', a, b)


def lora_triplet(kp):
    """Return (base_kp, lora_a_kp, lora_b_kp) if kp is a LoRA B key, else None."""
    name = kp[-1]
    if name == 'lora_b':
        return kp[:-1] + ('w',), kp[:-1] + ('lora_a',), kp
    if name.endswith('_lora_b'):
        base = name[:-len('_lora_b')]
        return kp[:-1] + (base,), kp[:-1] + (base + '_lora_a',), kp
    return None


def is_lora_b(kp):
    return kp[-1] == 'lora_b' or kp[-1].endswith('_lora_b')


def fold(f):
    """Return (flat_dict, report) with LoRA folded into base weights.

    flat_dict is identical in structure to f, but each LoRA base weight is
    replaced by W + SCALE * delta, lora_a is kept, and lora_b is zeroed.
    """
    keys = sorted(f.keys())
    out = {}
    handled = set()
    report = []
    for kp in keys:
        trip = lora_triplet(kp)
        if trip is None or trip[0] in handled:
            continue
        base_kp, a_kp, b_kp = trip
        w = f[base_kp]
        a = f[a_kp]
        b = f[b_kp]
        if base_kp[-1] == 'w':  # Einsum attn layer
            name = base_kp[-2]
            eqn = layer_eqn(name)
            assert eqn is not None, f'unknown einsum layer {name}'
            delta = einsum_lora_delta(eqn, a, b)
            kind = f'einsum:{eqn}'
        else:  # FeedForward: gating_einsum / linear
            delta = jnp.matmul(a, b)
            eqn = None
            kind = 'dot'
        out[base_kp] = w + SCALE * delta
        out[a_kp] = a
        out[b_kp] = jnp.zeros_like(b)
        handled.update([base_kp, a_kp, b_kp])
        report.append({
            'layer': '/'.join(base_kp[:-1]),
            'kind': kind,
            'eqn': eqn,
            'a_shape': list(a.shape),
            'b_shape': list(b.shape),
        })
    for kp in keys:
        if kp not in handled:
            out[kp] = f[kp]
    assert set(out.keys()) == set(f.keys())
    return out, report


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def checkpoint_manifest(ckpt_dir: Path) -> dict:
    files = {}
    for sub in ('params', 'assets'):
        base = ckpt_dir / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob('*')):
            if p.is_file():
                rel = str(p.relative_to(ckpt_dir))
                files[rel] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
    lines = ''.join(f'{k}:{files[k]["sha256"]}' for k in sorted(files))
    agg = hashlib.sha256(lines.encode()).hexdigest()
    return {'files': files, 'aggregate_sha256': agg}


def load_flat(ckpt_dir: Path):
    params = _model.restore_params(ckpt_dir / 'params', dtype=jnp.float32)
    return traverse_util.flatten_dict(params)


def save_checkpoint(out_dir: Path, out_flat: dict, src_ckpt: Path):
    """Save a flat param dict as a checkpoint dir (params + g6 assets + metadata)."""
    out_dir.mkdir(parents=True, exist_ok=False)
    out_tree = traverse_util.unflatten_dict(out_flat)
    ocp.PyTreeCheckpointer().save(str(out_dir / 'params'), {'params': out_tree})
    shutil.copytree(src_ckpt / 'assets', out_dir / 'assets')
    shutil.copy2(src_ckpt / '_CHECKPOINT_METADATA', out_dir / '_CHECKPOINT_METADATA')


def main():
    assert not OUT.exists(), f'output already exists: {OUT}'
    OUT.mkdir(parents=True)

    f6 = load_flat(G6)
    f7 = load_flat(G7)
    assert set(f6.keys()) == set(f7.keys()), 'key sets differ'
    keys = set(f6.keys())

    folded6, report6 = fold(f6)
    folded7, report7 = fold(f7)
    out = {k: (folded6[k] + folded7[k]) / 2 for k in keys}
    assert set(out.keys()) == keys

    out_tree = traverse_util.unflatten_dict(out)
    ocp.PyTreeCheckpointer().save(str(OUT / 'params'), {'params': out_tree})
    shutil.copytree(G6 / 'assets', OUT / 'assets')
    shutil.copy2(G6 / '_CHECKPOINT_METADATA', OUT / '_CHECKPOINT_METADATA')

    # round-trip verify
    p2 = _model.restore_params(OUT / 'params', dtype=jnp.float32)
    f2 = traverse_util.flatten_dict(p2)
    assert set(f2.keys()) == keys
    maxdiff = max(float(jnp.max(jnp.abs(out[k] - f2[k]))) for k in keys)
    zero_ok = all(float(jnp.max(jnp.abs(f2[k]))) == 0.0 for k in keys if is_lora_b(k))

    manifest = {
        'g6_8000': checkpoint_manifest(G6),
        'g7_10000': checkpoint_manifest(G7),
        'avg_v2': checkpoint_manifest(OUT),
    }
    receipt = {
        'inputs': {'g6_8000': str(G6), 'g7_10000': str(G7)},
        'output': str(OUT),
        'scale': SCALE,
        'folded_lora_layers': report6,
        'roundtrip_max_abs_diff': maxdiff,
        'lora_b_all_zero': zero_ok,
        'script_sha256': sha256_file(Path(__file__)),
        'manifest': manifest,
        'norm_stats_sha256': sha256_file(OUT / 'assets/hbot/g6/norm_stats.json'),
    }
    (OUT / 'avg_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({
        'output': str(OUT),
        'folded_layers': len(report6),
        'roundtrip_max_abs_diff': maxdiff,
        'lora_b_all_zero': zero_ok,
        'script_sha256': receipt['script_sha256'],
        'g6_aggregate': manifest['g6_8000']['aggregate_sha256'],
        'g7_aggregate': manifest['g7_10000']['aggregate_sha256'],
        'avg_v2_aggregate': manifest['avg_v2']['aggregate_sha256'],
    }, indent=2))


if __name__ == '__main__':
    main()
