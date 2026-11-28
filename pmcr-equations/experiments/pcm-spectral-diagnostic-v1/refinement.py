"""Frozen sigmoid PCM attention/transport controls on the same fixed development pairs."""

import argparse
import importlib.util
import json
from pathlib import Path
import resource
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import PLAN_SHA, MANIFEST_SHA, bindings, digest, margin_summary, probe, sources as spectral_sources

ANCHOR = probe.PAIR / 'runs/paired-v1/on/checkpoints/step-0020.pt'
ANCHOR_SHA = '3c35180dab48b54be962272d18d5b2a5274c5c8bfb95cae44df530a68b8086a6'
STATE_SHA = '43f2df9eeb85b02f7daaa006a25d8a55dba51c62f1f0b1df85ff4dc5e6d10bfd'


def sources():
    return {**spectral_sources(), str(Path(__file__).resolve().relative_to(probe.ROOT)): probe.sha(Path(__file__))}


def diagnose(torch, pcm, support, query, mask, group, record):
    from equation_pmcr.pcm import equation_1, equation_2, equation_3_attention, equation_4_attention, equation_5_attention, equation_7

    s, q = support.flatten(1), query.flatten(1)
    sf = s[:, mask]
    u, sigma, vh = equation_1(q.T @ sf, svd_fn=pcm.svd_fn)
    k = min(pcm.prototypes, len(sigma))
    if pcm.heads != 1 or k == 0:
        raise ValueError('this diagnostic requires a nonempty, single-head PCM')
    pq, ps = equation_2(q, sf, u, vh, k)
    a_s = equation_3_attention(ps, sf.T, q_proj=pcm.support_q, k_proj=pcm.support_k, v_proj=pcm.support_v)
    a_q = equation_4_attention(pq, q.T, q_proj=pcm.query_q, k_proj=pcm.query_k, v_proj=pcm.query_v)
    tokens = torch.cat((a_s, a_q))
    joint = equation_5_attention(tokens, q_proj=pcm.joint_q, k_proj=pcm.joint_k, v_proj=pcm.joint_v)
    weights = torch.sigmoid((pcm.joint_q(tokens) @ pcm.joint_k(tokens).T) / tokens.shape[1]**0.5)
    values = pcm.joint_v(tokens)
    torch.testing.assert_close(weights @ values, joint, rtol=2e-4, atol=2e-4)
    same = torch.arange(2*k, device=tokens.device) < k
    joint_same = weights.masked_fill(same[:, None] != same, 0) @ values
    ref = (ps @ pq.T).cpu().double()
    torch.testing.assert_close(ref, torch.diag(sigma[:k].cpu().double()), rtol=1e-3, atol=2e-3)
    ref_norm = ref.norm()
    left, right = u[:, :k].cpu().double(), vh[:k].cpu().double()
    neg = (q.T @ s[:, ~mask]).amax(dim=1).cpu().double()

    def measure(matrix):
        matrix = matrix.cpu().double()
        norm = matrix.norm()
        # Coordinates are fixed to the input paired SVD bases. This is an
        # offline affinity readout, not PCM or ALP prediction.
        raw_margin = (left @ matrix.T @ right).amax(dim=1) - neg
        unit_margin = (left @ (matrix * (ref_norm / norm)).T @ right).amax(dim=1) - neg if norm > 0 else None
        return {'norm_over_reference': float(norm / ref_norm), 'relative_residual': float((matrix-ref).norm()/ref_norm),
                'raw': margin_summary(torch, raw_margin, group),
                'reference_norm_matched': margin_summary(torch, unit_margin, group) if unit_margin is not None else None}

    mb = joint[:k] @ joint[k:].T
    record['rank'] = k
    record['stages'] = {'pre_attention': measure(ref), 'within_image': measure(a_s @ a_q.T),
                        'joint_self_only': measure(joint_same[:k] @ joint_same[k:].T), 'joint': measure(mb)}
    row, col = equation_7(ps, sf, pcm.normalizer), equation_7(pq, q, pcm.normalizer)
    product = row[:, None] * col
    record['stages']['independent_plan'] = measure(mb * product)
    try:
        plan = pcm.transport_solver(1 - mb, row, col, pcm.mu)
    except RuntimeError as error:
        if not str(error).startswith(('Sinkhorn did not converge', 'Sinkhorn converged in float64',
                                      'Explicit CPU64 transport cast-back failed')):
            raise
        record['cost_plan_failure'] = str(error)
        return
    record['transport'] = {'mass': float(plan.sum()), 'product_mass': float(product.sum()),
                           'row_l1': float((plan.sum(1) - row).abs().sum()), 'col_l1': float((plan.sum(0)-col).abs().sum()),
                           'plan_vs_product_l1': float((plan-product).abs().sum())}
    record['stages']['cost_plan'] = measure(mb * pcm.transport_for_loss(plan))


def execute(record, rows):
    import torch
    from torch.nn.functional import interpolate
    from equation_pmcr.factory import ExecutionProtocol, build_model

    if torch.__version__ != '2.12.0+xpu' or not torch.xpu.is_available():
        raise RuntimeError('requires Torch 2.12.0+xpu and an available XPU')
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('refinement_training', probe.PAIR / 'training.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    paired = json.loads(probe.TELEMETRY.read_text())['paired_plan']
    protocol = dict(paired['training_protocol']['protocol'])
    protocol.pop('execution_protocol', None)
    model = build_model(paired['choices_on'], ExecutionProtocol(**protocol), pcm_enabled=True,
                        crr_enabled=False, stage='gt', architecture_only_for_restore=True, initialization_seed=1234)
    saved = torch.load(ANCHOR, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'], strict=True)
    del saved
    if training.full_state_sha256(model) != STATE_SHA:
        raise ValueError('unexpected step-20 model state')
    model.to('xpu').eval()
    torch.xpu.reset_peak_memory_stats()
    head = []
    hook = model.few_shot_seg.cls_unit.register_forward_hook(lambda module, args, out: head.append(out[0]))
    try:
        with torch.no_grad():
            for row in rows:
                s, q, m, target = training.load_episode_tensors(row, 'xpu')
                head.clear()
                out = model(s, q, m, class_id=row['class_id'], isval=True, val_wsize=2)
                support, query = (out['features'][key][0] for key in ('support', 'query'))
                shape = query.shape[-2:]
                native = torch.cat(head, dim=1)
                torch.testing.assert_close(interpolate(native, size=target.shape[-2:], mode='bilinear'), out['logits'])
                truth = interpolate(target[:, None].float(), size=shape, mode='nearest').reshape(-1).bool()
                group = (2 * truth.to(torch.uint8) + native.argmax(1).reshape(-1)).cpu()
                mask = interpolate(m.reshape(1, 1, *m.shape[-2:]).float(), size=shape, mode='nearest').reshape(-1).bool()
                case = {key: row[key] for key in ('index', 'class_id', 'query_patient', 'support_patient', 'sha256')}
                record['cases'].append(case)
                diagnose(torch, model.pcm, support, query, mask, group, case)
    finally:
        hook.remove()
    if training.full_state_sha256(model) != STATE_SHA:
        raise ValueError('frozen checkpoint changed')
    record['xpu_peak_allocated_bytes'] = torch.xpu.max_memory_allocated()
    record['xpu_peak_reserved_bytes'] = torch.xpu.max_memory_reserved()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-digest')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    src, rows = sources(), bindings()
    if probe.sha(ANCHOR) != ANCHOR_SHA:
        raise ValueError('step-20 checkpoint SHA mismatch')
    if args.preflight:
        print(digest(src))
        return
    if args.output is None or args.source_digest != digest(src):
        parser.error('run requires --output and matching --source-digest')
    record = {'status': 'failed', 'sources': src, 'checkpoint_sha256': ANCHOR_SHA, 'model_sha256': STATE_SHA,
              'manifest_sha256': MANIFEST_SHA, 'plan_sha256': PLAN_SHA, 'cases': [], 'held_out': False, 'optimizer_steps': 0}
    with args.output.open('x') as stream:
        try:
            execute(record, rows)
            if sources() != src or bindings() != rows or probe.sha(ANCHOR) != ANCHOR_SHA or any(
                    probe.sha(Path(row['resolved_path'])) != row['sha256'] for row in rows):
                raise ValueError('source or input changed during the diagnostic')
            record['status'] = 'completed'
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            record['host_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            json.dump(record, stream, allow_nan=False, indent=2)
            stream.write('\n')


if __name__ == '__main__':
    main()
