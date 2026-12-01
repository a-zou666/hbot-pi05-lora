"""Self-check for the einsum-correct LoRA folding (supervisor ruling 11-10 step 4).

(a) Fold g6/8000 alone and, per LoRA layer, compare the original forward
    (W·x + scale·LoRA(x)) against the folded weight's forward (W'·x) on random
    inputs. Reports per-layer max |error| (float32; expect ~1e-5).
(b) Fixed observation + fixed random noise: infer original g6 vs folded g6 and
    report the max action difference.

Runs on CPU (JAX_PLATFORMS=cpu) so it cannot touch the GPUs.
"""

import json
import os
import re
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

BASE = Path(os.environ['HBOT_DATA_ROOT'], 'pi05')
sys.path.insert(0, str(BASE / 'tools'))

import avg_ckpt as ac  # noqa: E402
from flax import traverse_util  # noqa: E402
import openpi.models.model as _model  # noqa: E402

G6 = ac.G6
FOLD_G6 = BASE / 'openpi/checkpoints/g6_folded_selftest/bs32/8000'
FREE_DIM = 4  # small batch/sequence dims for random inputs


def random_input(eqn, w_layer, key):
    lhs, rhs, out = re.match(r'(.*),(.*)->(.*)', eqn).groups()
    rhs_dims = dict(zip(rhs, w_layer.shape))
    shape = [rhs_dims[c] if c in rhs_dims else FREE_DIM for c in lhs]
    return jax.random.normal(key, shape, dtype=jnp.float32)


def check_einsum(w_layer, a_layer, b_layer, eqn):
    """Per-layer (no depth dim) forward comparison for an Einsum layer."""
    x = random_input(eqn, w_layer, jax.random.key(0))
    eqn_a, eqn_b = ac.make_lora_eqns(eqn)
    base = jnp.einsum(eqn, x, w_layer)
    lora = jnp.einsum(eqn_a, x, a_layer)
    lora = jnp.einsum(eqn_b, lora, b_layer)
    orig = base + ac.SCALE * lora
    delta = ac.einsum_lora_delta(eqn, a_layer, b_layer)
    merged = jnp.einsum(eqn, x, w_layer + ac.SCALE * delta)
    return float(jnp.max(jnp.abs(orig - merged)))


def check_dot(w, a, b, x):
    base = jnp.matmul(x, w)
    lora = jnp.matmul(jnp.matmul(x, a), b)
    orig = base + ac.SCALE * lora
    delta = jnp.matmul(a, b)
    merged = jnp.matmul(x, w + ac.SCALE * delta)
    return float(jnp.max(jnp.abs(orig - merged)))


def check_feedforward(w, a, b):
    """w shape may be (2, F, H) [gating] or (H, F) [linear]."""
    if w.ndim == 3:
        n_gate, f_in, f_out = w.shape
        x = jax.random.normal(jax.random.key(1), (FREE_DIM, f_in), dtype=jnp.float32)
        return max(check_dot(w[i], a[i], b[i], x) for i in range(n_gate))
    f_in, f_out = w.shape
    x = jax.random.normal(jax.random.key(1), (FREE_DIM, f_in), dtype=jnp.float32)
    return check_dot(w, a, b, x)


def selfcheck_a(f_flat, folded_flat):
    results = []
    for kp in sorted(f_flat.keys()):
        trip = ac.lora_triplet(kp)
        if trip is None:
            continue
        base_kp, a_kp, b_kp = trip
        w = f_flat[base_kp]
        a = f_flat[a_kp]
        b = f_flat[b_kp]
        w_folded = folded_flat[base_kp]
        if base_kp[-1] == 'w':
            eqn = ac.layer_eqn(base_kp[-2])
            err = check_einsum(w[0], a[0], b[0], eqn)
            # also sanity-check the folded weight matches W + scale*delta
            delta = ac.einsum_lora_delta(eqn, a[0], b[0])
            fold_err = float(jnp.max(jnp.abs(w_folded[0] - (w[0] + ac.SCALE * delta))))
            kind = f'einsum:{eqn}'
        else:
            err = check_feedforward(w[0], a[0], b[0])
            delta = jnp.matmul(a[0], b[0])
            fold_err = float(jnp.max(jnp.abs(w_folded[0] - (w[0] + ac.SCALE * delta))))
            kind = 'dot'
        results.append({
            'layer': '/'.join(base_kp[:-1]),
            'kind': kind,
            'max_abs_err': err,
            'fold_weight_err': fold_err,
        })
    return results


def selfcheck_b():
    from robo_orchard_server.policy.pi05.loader import load_policy

    OBS = {
        'observation': {
            'state': np.zeros(8, dtype=np.float32),
            'images': {
                'ext1': np.zeros((224, 224, 3), dtype=np.uint8),
                'ext2': np.zeros((224, 224, 3), dtype=np.uint8),
                'wrist': np.zeros((224, 224, 3), dtype=np.uint8),
            },
        },
        'prompt': 'Lift white spoon.',
    }

    p6 = load_policy(str(G6), 'pi05_g6_cont', 'hbot_pi05_config')
    p6._rng = jax.random.key(0)
    a6 = np.asarray(p6.infer(OBS)['actions'], dtype=np.float32)
    del p6

    pf = load_policy(str(FOLD_G6), 'pi05_g6_cont', 'hbot_pi05_config')
    pf._rng = jax.random.key(0)
    af = np.asarray(pf.infer(OBS)['actions'], dtype=np.float32)

    diff = np.abs(a6 - af)
    return {
        'g6_actions_shape': list(a6.shape),
        'folded_actions_shape': list(af.shape),
        'diff_max': float(diff.max()),
        'diff_mean': float(diff.mean()),
        'g6_finite': bool(np.isfinite(a6).all()),
        'folded_finite': bool(np.isfinite(af).all()),
        'g6_abs_max': float(np.abs(a6).max()),
        'folded_abs_max': float(np.abs(af).max()),
    }


def main():
    f6 = ac.load_flat(G6)
    folded6, report6 = ac.fold(f6)

    # (a) per-layer comparison (in-memory; does not need the saved checkpoint)
    layer_results = selfcheck_a(f6, folded6)
    worst = max(r['max_abs_err'] for r in layer_results)
    worst_layer = [r for r in layer_results if r['max_abs_err'] == worst][0]['layer']

    # Save folded g6 as a checkpoint for (b)
    if FOLD_G6.exists():
        raise RuntimeError(f'{FOLD_G6} already exists')
    ac.save_checkpoint(FOLD_G6, folded6, G6)

    # (b) fixed-obs / fixed-noise inference comparison
    b_results = selfcheck_b()

    receipt = {
        'scale': ac.SCALE,
        'folded_layers': report6,
        'selfcheck_a': {
            'per_layer': layer_results,
            'worst_max_abs_err': worst,
            'worst_layer': worst_layer,
        },
        'selfcheck_b': b_results,
        'folded_checkpoint': str(FOLD_G6),
    }
    out = BASE / 'logs/selftest_fold.json'
    out.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
