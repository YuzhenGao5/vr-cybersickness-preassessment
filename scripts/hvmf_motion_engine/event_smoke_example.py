"""Synthetic event-interface example; writing this file does not execute a model.

Intended repository invocation:
  python event_smoke_example.py --asset-root models/hvmf --output <new-directory>
This is an engineering smoke fixture, not a human or scientific evaluation.
The packaging owner must explicitly authorize and run it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--asset-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory; no overwrite or retry.')
    root = args.asset_root.resolve()
    sys.path.insert(0, str(root / 'scripts/hvmf_mcl8'))
    import numpy as np
    import torch
    import runner as engine

    if not torch.cuda.is_available():
        raise RuntimeError('Verified runtime requires local CUDA PyTorch.')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    namespace = 'HVMF-COLLAB/engineering-event-v1/noise8401'
    run = engine.Runner('CONTINUOUS_HORIZON', 'outer', namespace=namespace)
    run.execution_fold = 0
    run._radius_override = True
    run.radius = 0.023660651185427786
    parents, scale = run.load_parents(0)
    model, _ = engine.parent.base.load_model('POSITION', 0, 2902)
    parent_before = run.hashes(parents)
    model_before = [engine.parent.base.loader.cal.thash(x) for x in model]

    # Explicit mathematical history, not a human excerpt. Query labels are not
    # participant identifiers. No recorded human future is supplied.
    cohort = dict(
        history=np.tile(np.array([0., .06]), (1, 20, 1)),
        person=np.array(['synthetic-engineering-fixture']),
        query_id=np.array(['synthetic-joint-return-v1']),
        lower=np.array([.55]), upper=np.array([.65]),
        lower_open=np.array([False]), upper_open=np.array([False]),
        initial_speed=np.array([.6]), target=np.array([[0., 1.44]]),
        radius=np.array([0.0724774988094423]),
    )
    result = run.event_run('JOINT_RETURN', cohort, np.array([0]), 0,
                           parents, scale, model, 'MCL8', 2902, ticks=84)
    assert parent_before == run.hashes(parents)
    assert model_before == [engine.parent.base.loader.cal.thash(x) for x in model]
    assert run.ledger['optimizer_updates'] == 0
    assert run.ledger['actual_generated_motion_ticks'] == 8 * 84
    assert np.isfinite(result['increments']).all()
    # Event failures remain recorded after execution constraints are released.
    assert np.array_equal(result['strict_final_failure'], result['final_failure'])
    assert np.array_equal(result['strict_failure_tick'], result['failure_tick'])
    args.output.mkdir(parents=True, exist_ok=False)
    arrays_path = args.output / 'raw_event_output.npz'
    with arrays_path.open('xb') as handle:
        np.savez_compressed(handle, **result)
    receipt = dict(
        status='ENGINEERING_INTERFACE_EXECUTED', family='JOINT_RETURN',
        variant='CONTINUOUS_HORIZON', fold=0, trainingSeed=2902,
        namespace=namespace, ticksPerMember=84, members=8,
        syntheticHistory=True, scientificEvaluation=False,
        finalFailure=result['final_failure'].tolist(),
        originalFailureCodesPreserved=True, weightsUnchanged=True,
        optimizerUpdates=0, ledger=run.ledger,
        rawFileSha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
    )
    with (args.output / 'receipt.json').open('x', encoding='utf8') as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(receipt, allow_nan=False))


if __name__ == '__main__':
    main()
