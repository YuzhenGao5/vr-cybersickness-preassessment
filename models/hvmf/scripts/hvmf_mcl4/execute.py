"""MCL4 production execution draft. Explicit CLI only; no work on import."""
from m4common import *
import argparse
import gc
import shutil
import traceback
import torch

engine = module('MCL4_production_engine', CODE/'engine.py')
model_api = engine.prob
ARMS = ['COND_ZERO', 'REPLAN1', 'HUMAN', 'TASK', 'DENSE']
LEARNED = ['HUMAN', 'TASK', 'DENSE']
SCOPES = ['MACRO'] + FAMILIES
MEMBERS = 8
BATCH_QUERIES = 16
EXPECTED_TICKS = {'technical': 6912, 'principal': 1_447_872}


def model_record(arm, fold, seed):
    assert arm in ARMS and fold in range(4) and seed in SEEDS
    parent_manifest = L3/'training_FLEX_manifest.json'
    parent_run = read(parent_manifest)
    assert parent_run['status'] == 'COMPLETE'
    parent = parent_run['models'][f'FLEX_SELECTIVE_fold{fold}_seed{seed}']
    assert binding(L3/parent['checkpoint']) == parent['binding']
    result = dict(arm=arm, fold=fold, training_seed=seed,
        parent=dict(path=str((L3/parent['checkpoint']).relative_to(ROOT)), binding=parent['binding'],
                    manifest=binding(parent_manifest), selected_step=parent['selected_step']))
    if arm in LEARNED:
        path = OUT/f'training_{arm}_manifest.json'
        trained = read(path)
        assert trained['status'] == 'COMPLETE'
        rec = trained['models'][f'{arm}_fold{fold}_seed{seed}']
        assert rec['selected_step'] == 800, 'Only frozen final800 is permitted'
        assert binding(OUT/rec['checkpoint']) == rec['binding']
        result.update(checkpoint=rec['checkpoint'], binding=rec['binding'], selected_step=800,
                      training_manifest=binding(path))
    else:
        result.update(checkpoint=None, binding=None, selected_step=None)
    return result


def load_model(arm, fold, seed):
    """Return (read-only matching FLEX_SELECTIVE prior, trained head or None)."""
    rec = model_record(arm, fold, seed)
    # Same read-only loader as engine.Runner.load_prior; no parent forward.
    prior = engine.prior_api.load_model('FLEX', 'SELECTIVE', fold, seed)[0]
    head = None
    if arm in LEARNED:
        ck = torch.load(OUT/rec['checkpoint'], map_location='cpu', weights_only=False)
        if 'selected_step' in ck:
            assert ck['selected_step'] == 800
        norm = ck['normalization']
        head = model_api.FeedbackHead(norm['center'], norm['scale'], seed)
        head.load_state_dict(ck['selected_state'])
        head = head.cuda().eval().requires_grad_(False)
    return prior.eval().requires_grad_(False), head


def exclusive_receipt(name, value):
    assert not (OUT/'manifest.json').exists(), 'Sealed branch'
    path = OUT/name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        stream.write(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def preserve_cohorts():
    cohorts, records = {}, {}
    for scope in SCOPES:
        source = L3/f'cohorts/{scope}.npz'
        path = OUT/f'cohorts/{scope}.npz'
        bb = binding(source)
        if path.exists():
            assert binding(path) == bb, ('Existing cohort is not the identical source', scope)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as src, path.open('xb') as dst:
                shutil.copyfileobj(src, dst, 2**20)
            assert binding(path) == bb
        cohorts[scope] = arrays(path)
        records[scope] = dict(path=path.relative_to(OUT).as_posix(), binding=bb,
                              source=source.relative_to(ROOT).as_posix())
    assert {s: len(c['person']) for s,c in cohorts.items()} == {
        'MACRO':379, 'SPEED_RETURN':295, 'JOINT_RETURN':295, 'LOW_CYCLE':379}
    return cohorts, records


class Runner(engine.Runner):
    def __init__(self, arm, scope, protocol):
        super().__init__(arm, training=False, namespace=None)
        self.arm, self.scope = arm, scope
        self.filename = f'{"technical_execution" if scope == "technical" else "execution"}_{arm}_manifest.json'
        self.previous_ticks, self.previous_resources = previous_compute(exclude=(self.filename,))
        previous_execution = {name:r for name,r in self.previous_resources.items()
                              if name.startswith(('execution_', 'technical_execution_'))}
        self.used_cpu = sum(float(r.get('cpu_seconds',0)) for r in previous_execution.values())
        self.used_wall = sum(float(r.get('wall_seconds',0)) for r in previous_execution.values())
        budget = protocol['budget']
        cpu = budget['execution_cpu_s']-self.used_cpu
        wall = budget['execution_wall_s']-self.used_wall
        assert cpu > 0 and wall > 0, 'Cumulative execution resource budget exhausted'
        self.resource = Resource(cpu=cpu, wall=wall, rss=8*2**30, gpu=6*2**30)
        self.tick_cap = budget['actual_motion_ticks_cap']
        self.expected_ticks = EXPECTED_TICKS[scope]
        assert self.previous_ticks+self.expected_ticks <= self.tick_cap, 'Whole run would exceed global attempted-tick budget'
        self.records, self.weights, self.cohorts = [], [], {}
        self.hooks, self.forward_rows = [], {}
        self.pending_label = None
        self.provenance = dict(protocol=binding(OUT/'protocol.json'),
            runtime_admission=binding(OUT/'technical_runtime_admission.json'),
            code={name:binding(CODE/name) for name in ['execute.py','engine.py','model.py','m4common.py']})
        if scope == 'principal':
            admission = OUT/f'execution_admission_{arm}.json'
            assert read(admission)['status'] == 'PASS'
            technical = OUT/f'technical_execution_{arm}_manifest.json'
            assert read(technical)['status'] == 'COMPLETE'
            approved = read(admission)
            assert approved['technical_execution'] == binding(technical), 'Stale technical admission'
            assert approved['implementation'] == self.provenance['code'], 'Stale execution implementation'
            self.provenance.update(execution_admission=binding(admission), technical_execution=binding(technical))

    def charge(self, name, rows):
        super().charge(name, rows)
        attempted = self.ledger['attempted_motion_ticks']
        assert attempted <= self.expected_ticks, 'Per-arm sample budget exceeded'
        assert self.previous_ticks+attempted <= self.tick_cap, 'Global attempted-tick budget exceeded'

    def hook(self, name, net):
        def count(module0, args, result):
            self.forward_rows[name] = self.forward_rows.get(name, 0)+len(args[0])
        self.hooks.append(net.register_forward_hook(count))

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def persist(self, status, **extra):
        save(self.filename, dict(status=status, at=now(), arm=self.arm, scope=self.scope,
            records=self.records, weights=self.weights, cohorts=self.cohorts,
            ledger=self.ledger, forward_rows=self.forward_rows,
            resources=self.resource.snapshot(torch), previous_resources=self.previous_resources,
            previous_attempted_ticks=self.previous_ticks,
            cumulative_attempted_ticks=self.previous_ticks+self.ledger['attempted_motion_ticks'],
            cumulative_execution_cpu_seconds=self.used_cpu+self.resource.snapshot(torch)['cpu_seconds'],
            cumulative_execution_wall_seconds=self.used_wall+self.resource.snapshot(torch)['wall_seconds'],
            expected_ticks=self.expected_ticks, provenance=self.provenance,
            random_semantics='Unchanged historical tapes, namespace=None; no rejection, retry, smoothing or member selection.',
            forward_accounting='Module row counts overlap by nesting; attempted/actual motion ticks are unique.', **extra))

    def store(self, path, z, family, fold, seed, ids, offset):
        ticks = 24 if family == 'MACRO' else 84
        assert z['increments'].shape == (len(ids), MEMBERS, ticks, 2)
        assert np.isfinite(z['increments']).all()
        npz(path, **z)
        self.records.append(dict(kind='macro' if family=='MACRO' else 'event', family=family,
            arm=self.arm, training_seed=seed, variant=f'{self.arm}_seed{seed}', fold=fold,
            indices=np.asarray(ids), offset=offset, queries=len(ids), members=MEMBERS, ticks=ticks,
            path=path, binding=binding(OUT/path)))
        self.pending = None
        self.pending_label = None
        self.resource.check(torch)
        self.persist('RUNNING')


def run(arm, scope):
    protocol = check()
    implementation = read(OUT/'execution_implementation_manifest.json')
    for name, bb in implementation['files'].items():
        assert binding(CODE/name) == bb, ('Execution stage implementation changed', name)
    assert arm in ARMS and scope in EXPECTED_TICKS
    assert read(OUT/'technical_runtime_admission.json')['status'] == 'PASS'
    filename = f'{"technical_execution" if scope == "technical" else "execution"}_{arm}_manifest.json'
    assert not (OUT/filename).exists(), 'No rerun or overwrite'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = Runner(arm, scope, protocol)
    exclusive_receipt(filename, dict(status='RUNNING', at=now(), arm=arm, scope=scope,
                                     provenance=runner.provenance, ledger=runner.ledger))
    try:
        cohorts, runner.cohorts = preserve_cohorts()
        runner.persist('RUNNING')
        for fold in range(4):
            parents, scale = runner.load_parents(fold)
            parent_hash = runner.hashes(parents)
            for seed in SEEDS:
                prior, head = load_model(arm, fold, seed)
                packet_hash = runner.m.bf.tensor_hash(prior.state_dict())
                head_hash = None if head is None else runner.m.bf.tensor_hash(head.state_dict())
                rec = model_record(arm, fold, seed)
                for name, net in parents.items():
                    runner.hook(f'fold{fold}/seed{seed}/{name}', net)
                runner.hook(f'fold{fold}/seed{seed}/net.gru', parents['net'].gru)
                runner.hook(f'fold{fold}/seed{seed}/net.head', parents['net'].head)
                for name, net in [('prior',prior), ('prior.parent',prior.parent), ('prior.adapter',prior.adapter)]:
                    runner.hook(f'fold{fold}/seed{seed}/{name}', net)
                if head is not None:
                    runner.hook(f'fold{fold}/seed{seed}/feedback',head)
                scopes = ['MACRO', FAMILIES[fold%3]] if scope=='technical' else SCOPES
                for family in scopes:
                    cohort = cohorts[family]
                    selected = np.flatnonzero(cohort['fold']==fold)
                    if scope=='technical':
                        selected = selected[:1]
                    assert len(selected)
                    for offset in range(0,len(selected),BATCH_QUERIES):
                        ids = selected[offset:offset+BATCH_QUERIES]
                        prefix = 'technical/' if scope=='technical' else ''
                        directory = 'macro_actual' if family=='MACRO' else f'actual/{family}'
                        path = f'{prefix}{directory}/{arm}_seed{seed}/fold{fold}_batch{offset}.npz'
                        assert not (OUT/path).exists(), path
                        runner.pending_label = dict(arm=arm, fold=fold, seed=seed, family=family,
                                                    indices=ids, offset=offset, path=path, checkpoint=rec)
                        runner.persist('RUNNING', current_batch=runner.pending_label)
                        if family=='MACRO':
                            z = runner.macro_run(cohort,ids,fold,parents,scale,(prior,head))
                        else:
                            z = runner.event_run(family,cohort,ids,fold,parents,scale,(prior,head),arm,seed)
                        runner.store(path,z,family,fold,seed,ids,offset)
                        del z
                assert packet_hash == runner.m.bf.tensor_hash(prior.state_dict())
                assert head_hash == (None if head is None else runner.m.bf.tensor_hash(head.state_dict()))
                runner.weights.append(dict(fold=fold, seed=seed, model=rec,
                    prior_tensor_hash=packet_hash, head_tensor_hash=head_hash, unchanged=True))
                runner.remove_hooks()
                del prior, head
                gc.collect()
            assert parent_hash == runner.hashes(parents)
            runner.weights.append(dict(fold=fold, original_parent_hashes=parent_hash, unchanged=True))
            del parents
            gc.collect()
            torch.cuda.empty_cache()
            runner.resource.check(torch)
            runner.persist('RUNNING')
            print(json.dumps(clean(dict(stage='execution',arm=arm,scope=scope,fold=fold,
                  ledger=runner.ledger,resources=runner.resource.snapshot(torch)))),flush=True)
        for key in ['attempted_motion_ticks','actual_generated_motion_ticks','selected_sample_rows']:
            assert runner.ledger[key] == EXPECTED_TICKS[scope], (key,runner.ledger[key])
        assert runner.ledger['optimizer_updates']==0 and not runner.scores
        for name, bb in runner.provenance['code'].items():
            assert binding(CODE/name)==bb
        check()
        runner.persist('COMPLETE', all_paths_retained=True, original_and_candidate_weights_unchanged=True)
    except BaseException as exc:
        trace = traceback.format_exc()
        partial = {}
        if runner.pending is not None:
            try:
                values = runner.pending.output(complete=False)
                values.update({f'last_attempt_{k}':engine.numpy(v) for k,v in runner.pending.last_attempt.items()})
                if runner.pending_label is not None:
                    values['indices'] = np.asarray(runner.pending_label['indices'])
                if values:
                    path = f'failed/{arm}_{scope}_partial.npz'
                    npz(path,**values)
                    partial = dict(path=path,binding=binding(OUT/path))
            except BaseException as err:
                partial = dict(preservation_error=repr(err),traceback=traceback.format_exc())
        runner.persist('FAILED_STOPPED',error=repr(exc),traceback=trace,
                       failed_context=runner.pending_label,partial=partial,automatic_retry=False)
        raise
    finally:
        runner.remove_hooks()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--scope',choices=['technical','principal'],required=True)
    args=parser.parse_args()
    run(args.arm,args.scope)
