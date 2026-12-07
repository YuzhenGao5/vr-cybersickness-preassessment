"""Score frozen predictions only using the pre-training motion definitions.

No fitting, generation, checkpoint selection, or mutation of historical evidence.
Run after generation_manifest.json declares COMPLETE. All seed scores stay
separate until participant-level averaging. This file implements the already
frozen motion_metric_protocol.json; it does not define new acceptance rules.
"""
from __future__ import annotations

from common import *
import csv
import time
import traceback
from scipy.stats import wasserstein_distance
from motion_metrics import evaluate, feature_map, classify_family

BASE_METHODS = ('world_ar1', 'world_ar2', 'donor_world', 'local_fixed', 'local_speed')
RAW_METHODS = ('human',) + BASE_METHODS + tuple(f'gru_seed{s}' for s in SEEDS) + tuple(f'det_seed{s}' for s in SEEDS)
METHODS = RAW_METHODS + ('gru', 'det')
SIGNALS = ('speed', 'acceleration', 'jerk', 'tangential_acceleration',
           'translation_heading_rate', 'curvature', 'chord_direction_rate_abs',
           'chord_curvature', 'lateral_acceleration_abs', 'interior_acceleration', 'interior_jerk')
SEAM_NAMES = ('seam_velocity_change', 'seam_acceleration', 'seam_jerk')
FIGURE_METHODS = ('human', 'world_ar1', 'world_ar2', 'donor_world', 'local_speed',
                  'gru_seed1701', 'gru_seed1702', 'gru_seed1703', 'det_seed1701')
EVENT_METRICS = {'W1_complete_low_duration': ('low', 5, 4),
                 'W1_complete_turn_duration': ('turn', 5, 4),
                 'W1_complete_acceleration_duration': ('acceleration_runs', 5, None),
                 'W1_complete_deceleration_duration': ('acceleration_runs', 5, None)}


def mean(x, axis=None):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return np.divide(np.where(ok, x, 0).sum(axis=axis), ok.sum(axis=axis),
                     out=np.full(np.shape(np.sum(x, axis=axis)), np.nan), where=ok.sum(axis=axis)>0)


def statistics(values):
    x = np.asarray(values, float)
    valid = np.isfinite(x)
    if not valid.any():
        return {'mean': None, 'ci95': [None, None], 'participants': 0}
    # Retain the canonical22 rows, including unavailable slots. The common RNG
    # draws the same participant identities jointly for all metrics/horizons.
    rng = np.random.default_rng(BOOT_SEED)
    boot = mean(x[rng.integers(0, len(x), (2000, len(x)))],axis=1)
    return {'mean': float(mean(x)), 'ci95': np.quantile(boot[np.isfinite(boot)], [.025, .975]).tolist(),
            'participants': int(valid.sum()),'valid_bootstrap_replicates':int(np.isfinite(boot).sum())}


def paired(values_a, values_b, eligible_a, eligible_b, people):
    valid = np.isfinite(values_a) & np.isfinite(values_b) & eligible_a & eligible_b
    diff = values_a[valid]-values_b[valid]
    st = statistics(np.where(valid,values_a-values_b,np.nan))
    return {'mean_difference': st['mean'], 'ci95': st['ci95'],
            'paired_participants': st['participants'], 'supported': len(diff)>=12,
            'improved_people': int(np.sum(diff<0)), 'worsened_people': int(np.sum(diff>0)),
            'eligible_people': np.asarray(people)[valid].tolist(),
            'inference': 'participant-paired descriptive bootstrap; lower discrepancy is better'}


def values_and_support(arr, person_indices):
    """Flatten values and count unique queries having any defined observation."""
    a = np.asarray(arr)[person_indices]
    finite = np.isfinite(a)
    count = int(finite.sum())
    qcount = int(finite.reshape(len(person_indices), -1).any(axis=1).sum()) if len(person_indices) else 0
    return a[finite], count, qcount


def scalar_summary(arr, indices):
    a = np.asarray(arr, float)[indices]
    qm = mean(a, axis=1)
    finite = np.isfinite(a)
    return float(mean(qm)), int(finite.sum()), int(np.isfinite(qm).sum())


def event_values(result, key, indices):
    table, col_complete, duration_col = EVENT_METRICS[key]
    rows = result['events'][table]
    if not len(rows):
        return np.empty(0), 0, 0
    mask = np.isin(rows[:, 0].astype(int), indices) & (rows[:, col_complete]==1)
    if key.endswith('_acceleration_duration'):
        mask &= rows[:, 4]==1
    elif key.endswith('_deceleration_duration'):
        mask &= rows[:, 4]==-1
    rr = rows[mask]
    vals = rr[:, duration_col]*.1 if duration_col is not None else (rr[:, 3]-rr[:, 2])*.1
    return vals, len(vals), len(set(rr[:, 0].astype(int)))


def recovery_support(result, indices):
    fm = feature_map(result)
    current = fm['current_low'][indices].astype(bool)
    low = result['base']['low'][indices].astype(bool)
    prev = np.concatenate((current[..., None], low[:, :, :-1]), axis=2)
    exits = prev & ~low
    # Match the unchanged V1.1 recovery implementation: e+6 < H.
    if low.shape[2] <= 6:
        return 0, 0
    exits = exits[:, :, :-6]
    return int(exits.sum()), int(exits.any(axis=(1, 2)).sum())


def event_scalar_support(result, name, indices):
    if name.startswith('recovery_'):
        return recovery_support(result, indices)
    table = None
    if name in ('complete_dwell_mean',):
        key = 'W1_complete_low_duration'
    elif name == 'turn_complete_duration_mean':
        key = 'W1_complete_turn_duration'
    elif name in ('acceleration_complete_duration_mean', 'deceleration_complete_duration_mean'):
        key = 'W1_complete_'+name.replace('_complete_duration_mean', '_duration')
    else:
        return None
    _, count, qcount = event_values(result, key, indices)
    return count, qcount


def hist_person(probability, indices):
    p = np.asarray(probability)[indices]
    member_mean = mean(p, axis=1)
    return mean(member_mean, axis=0)


def person_metrics(result, human, indices):
    """Return raw scalars and their discrepancies, each with explicit support."""
    fm, hm = feature_map(result), feature_map(human)
    values, eligible, samples, queries = {}, {}, {}, {}
    def add(name, value, count, qcount, support):
        values[name] = float(value)
        samples[name], queries[name] = int(count), int(qcount)
        eligible[name] = bool(support and np.isfinite(value))
    for name, arr in fm.items():
        val, count, qcount = scalar_summary(arr, indices)
        hv, hc, hq = scalar_summary(hm[name], indices)
        support = qcount>=3
        human_support = hq>=3
        evt = event_scalar_support(result, name, indices)
        hev = event_scalar_support(human, name, indices)
        if evt is not None:
            count, qcount = evt
            hc, hq = hev
            support = count>=5 and qcount>=3
            human_support = hc>=5 and hq>=3
        if name.startswith('direction_rate_abs_speed_bin') or name.startswith('chord_speed_direction_rate_bin'):
            label = ('speed_bin' if name.startswith('direction_rate_abs_speed_bin') else 'direction_rate_bin')+name[-1]
            counts = result['support']['speed_direction_bins'][label][indices]
            hcounts = human['support']['speed_direction_bins'][label][indices]
            count, qcount = int(counts.sum()), int((counts.sum(axis=1)>0).sum())
            hc, hq = int(hcounts.sum()), int((hcounts.sum(axis=1)>0).sum())
            support, human_support = count>=30 and qcount>=3, hc>=30 and hq>=3
        add(name, val, count, qcount, support)
        add('ABS_'+name, abs(val-hv), min(count, hc), min(qcount, hq), support and human_support)
    for name in SIGNALS:
        x = result['base']['signals'].get(name, result['signals'].get(name))
        y = human['base']['signals'].get(name, human['signals'].get(name))
        xx, nc, nq = values_and_support(x, indices)
        yy, hc, hq = values_and_support(y, indices)
        val = wasserstein_distance(xx, yy) if len(xx) and len(yy) else np.nan
        add('W1_'+name, val, min(nc, hc), min(nq, hq), min(nc, hc)>=30 and min(nq, hq)>=3)
    # Seam W1 is a distribution summary: preserve the frozen >=30-value rule
    # even when it leaves few eligible human participants. Descriptive scalar
    # seams remain available, but cannot silently replace the predeclared key.
    for name in SEAM_NAMES:
        xx, nc, nq = values_and_support(fm[name], indices)
        yy, hc, hq = values_and_support(hm[name], indices)
        val = wasserstein_distance(xx, yy) if len(xx) and len(yy) else np.nan
        add('W1_'+name, val, min(nc, hc), min(nq, hq), min(nc, hc)>=30 and min(nq, hq)>=3)
    for name in EVENT_METRICS:
        xx, nc, nq = event_values(result, name, indices)
        yy, hc, hq = event_values(human, name, indices)
        val = wasserstein_distance(xx, yy) if len(xx) and len(yy) else np.nan
        add(name, val, min(nc, hc), min(nq, hq), min(nc, hc)>=5 and min(nq, hq)>=3)
    for label, key, count_key in [('speed_direction_joint', 'speed_direction_joint_probability', 'speed_direction_joint_counts'),
                                  ('direction_world', 'direction_world_probability', 'direction_world_counts')]:
        pp, hp = hist_person(result[key], indices), hist_person(human[key], indices)
        finite = np.isfinite(pp) & np.isfinite(hp)
        tv = .5*np.abs(pp-hp).sum() if finite.all() else np.nan
        rc, hcount = result[count_key][indices], human[count_key][indices]
        count, hc = int(rc.sum()), int(hcount.sum())
        qcount = int(rc.reshape(len(indices), -1).sum(axis=1).astype(bool).sum())
        hq = int(hcount.reshape(len(indices), -1).sum(axis=1).astype(bool).sum())
        supported = min(count, hc)>=30 and min(qcount, hq)>=3
        # Every training speed bin must meet the frozen per-bin support rule for
        # the joint family. Empty or unsupported bins cannot pass via a TV score.
        if label == 'speed_direction_joint':
            for b in range(3):
                for c in (rc, hcount):
                    bc = c[:, :, b, :]
                    supported &= bc.sum()>=30 and (bc.sum(axis=(1, 2))>0).sum()>=3
        add('ABS_'+label+'_total_variation', tv, min(count, hc), min(qcount, hq), supported)
    return values, eligible, samples, queries


def synthetic_validation():
    """Independent aggregation examples, without loading project trajectories."""
    checks = {}
    history = np.stack([np.arange(21)*.1,np.zeros(21)],axis=1)
    human_future = history[-1]+np.stack([np.arange(1,25)*.1,np.zeros(24)],axis=1)
    model_future = history[-1]+np.stack([np.arange(1,25)*.2,np.zeros(24)],axis=1)
    hh = np.tile(history[None],(3,1,1))
    human = evaluate(hh,np.tile(human_future[None,None],(3,1,1,1)),[.05,.3,.8,None])
    model = evaluate(hh,np.tile(model_future[None,None],(3,2,1,1)),[.05,.3,.8,None])
    vals,eligible,counts,queries = person_metrics(model,human,np.arange(3))
    assert np.isclose(vals['W1_speed'],1.) and eligible['W1_speed']
    checks['independent_speed_w1'] = vals['W1_speed']
    assert np.isclose(vals['speed_mean'],2.) and np.isclose(vals['ABS_speed_mean'],1.)
    checks['member_query_scalar_aggregation'] = True
    assert counts['W1_speed']==72 and queries['W1_speed']==3
    checks['truth_member_support_not_multiplied'] = True
    assert not eligible['W1_seam_velocity_change'] and counts['W1_seam_velocity_change']==3
    checks['frozen_seam_minimum_not_relaxed'] = True
    assert not eligible['ABS_speed_direction_joint_total_variation']
    checks['empty_speed_bins_not_passed'] = True
    zeros,_,_,_ = person_metrics(human,human,np.arange(3))
    assert zeros['W1_speed']==0 and zeros['ABS_chord_direction_valid_fraction']==0
    checks['same_human_zero_discrepancy'] = True
    pp = paired(np.arange(22.)-1,np.arange(22.),np.ones(22,bool),np.ones(22,bool),[str(x) for x in range(22)])
    assert pp['supported'] and pp['mean_difference']==-1 and pp['ci95']==[-1.,-1.] and pp['improved_people']==22
    checks['paired_participant_bootstrap'] = True
    no = paired(np.arange(11.),np.arange(11.),np.ones(11,bool),np.ones(11,bool),[str(x) for x in range(11)])
    assert not no['supported']
    checks['fewer_than12_paired_people_unsupported'] = True
    return {'status':'PASS','checks':checks,'synthetic_only':True}


def run():
    if (OUT/'manifest.json').exists():
        raise RuntimeError('sealed experiment cannot be rescored in place')
    frozen_check()
    receipt = read(OUT/'generation_manifest.json')
    assert receipt['status']=='COMPLETE' and receipt['numerical_failures']==0
    for name, b in receipt['files'].items():
        assert binding(OUT/'predictions'/name)==b
    start = time.monotonic()
    validation = synthetic_validation()
    people = read(OUT/'participant_split_manifest.json')['outer_original']['fit_people']
    bins = read(OUT/'evidence/speed_direction_bins.json')
    protocol = read(OUT/'motion_metric_protocol.json')
    seedpaths, seedids = {}, {}
    for seed in SEEDS:
        with np.load(OUT/'predictions'/f'seed{seed}.npz', allow_pickle=False) as a:
            seedpaths[seed] = {'stochastic': a['paths'], 'deterministic': a['det_paths'],
                               'lengths': a['lengths'], 'history': a['history']}
            seedids[seed] = {str(q):i for i, q in enumerate(a['query_id'])}
    all_records = {}
    figure_arrays = {'people': np.asarray(people), 'methods': np.asarray(FIGURE_METHODS)}
    event_support = {}
    metric_names = None
    for h in HORIZONS:
        with np.load(BASE/f'evidence/predictions/h{h:03d}.npz', allow_pickle=False) as a:
            histories, truths = a['history'], a['truth']
            qids, persons, folds = a['query_id'], a['person'], a['fold']
            bpaths = {name:a['pred__'+name] for name in BASE_METHODS}
        hrecords = {}
        figraw = {}
        event_support[str(h)] = {}
        figure_arrays[f'h{h:03d}__query_id'] = qids
        figure_arrays[f'h{h:03d}__query_person'] = persons
        for fold in range(4):
            fi = np.flatnonzero(folds==fold)
            human = evaluate(histories[fi], truths[fi, None], bins[str(fold)])
            for method in RAW_METHODS:
                if method=='human':
                    res = human
                elif method in BASE_METHODS:
                    res = evaluate(histories[fi], bpaths[method][fi], bins[str(fold)])
                else:
                    seed = int(method.rsplit('seed', 1)[1])
                    idx = np.array([seedids[seed][str(q)] for q in qids[fi]])
                    assert np.all(seedpaths[seed]['lengths'][idx]>=h)
                    assert np.array_equal(histories[fi], seedpaths[seed]['history'][idx])
                    key = 'stochastic' if method.startswith('gru') else 'deterministic'
                    fut = seedpaths[seed][key][idx, :, :h]
                    if not np.isfinite(fut).all():
                        raise ValueError('Nonfinite trajectory retained: cannot silently drop '+method)
                    res = evaluate(histories[fi], fut, bins[str(fold)])
                for person in sorted(set(persons[fi])):
                    ii = np.flatnonzero(persons[fi]==person)
                    stats = person_metrics(res, human, ii)
                    if metric_names is None:
                        metric_names = list(stats[0])
                    assert metric_names == list(stats[0])
                    hrecords[(method, person)] = stats
                    event_support[str(h)].setdefault(method, {})[str(person)] = {
                        name: {'events': event_values(res, name, ii)[1],
                               'distinct_queries': event_values(res, name, ii)[2]}
                        for name in EVENT_METRICS}
                    event_support[str(h)][method][str(person)]['recovery'] = dict(zip(('events','distinct_queries'), recovery_support(res, ii)))
                    if method in FIGURE_METHODS and h in (24, 36, 100):
                        prefix = f'h{h:03d}__{method}'
                        pi = people.index(str(person))
                        for label, arr in [('direction_world_probability', res['direction_world_probability']),
                                           ('speed_direction_joint_probability', res['speed_direction_joint_probability'])]:
                            dest = prefix+'__'+label
                            if dest not in figure_arrays:
                                figure_arrays[dest] = np.full((len(people),)+arr.shape[2:], np.nan)
                            figure_arrays[dest][pi] = hist_person(arr, ii)
                        if h>=36:
                            for label, psd, freq in [('speed', res['base']['psd'], res['base']['frequency']),
                                                     ('tangential', res['tangential_psd'], res['tangential_psd_frequency'])]:
                                dest = prefix+'__'+label+'_psd_by_person'
                                if dest not in figure_arrays:
                                    figure_arrays[dest] = np.full((len(people), len(freq)), np.nan)
                                figure_arrays[dest][pi] = mean(mean(psd[ii], axis=1), axis=0)
                                figure_arrays[f'h{h:03d}__frequency'] = freq
                        if h in (24,100):
                            for sig in ('speed','acceleration','jerk','tangential_acceleration','chord_direction_rate_abs','lateral_acceleration_abs','chord_curvature'):
                                arr = res['base']['signals'].get(sig, res['signals'].get(sig))
                                vals, _, _ = values_and_support(arr, ii)
                                # Fixed evenly spaced ranks in source array order, no value sorting.
                                ix = np.linspace(0, len(vals)-1, min(1000,len(vals)), dtype=int) if len(vals) else np.empty(0,int)
                                dest = prefix+'__sample_'+sig
                                figraw.setdefault(dest, []).append(vals[ix])
                                figraw.setdefault(dest+'_person_index', []).append(np.full(len(ix),pi,int))
                if method in FIGURE_METHODS and h in (24,100):
                    prefix = f'h{h:03d}__{method}'
                    for name, rows in res['events'].items():
                        rows = rows.copy()
                        if len(rows):
                            rows[:, 0] = fi[rows[:, 0].astype(int)]
                        figraw.setdefault(prefix+'__events_'+name, []).append(rows)
                    for name, vals in res['profiles'].items():
                        if name=='offset_steps':
                            figure_arrays['profile_offset_seconds'] = vals*.1
                            continue
                        vals = vals.copy()
                        if name.endswith('_ids') and len(vals):
                            vals[:, 0] = fi[vals[:, 0].astype(int)]
                        figraw.setdefault(prefix+'__profiles_'+name, []).append(vals)
            print('motion scoring horizon', h, 'fold', fold, 'complete', flush=True)
        # A seed unavailable for a participant/metric remains unavailable in the
        # primary summary: do not silently select a favorable available seed.
        for aggregate, prefix in [('gru','gru_seed'),('det','det_seed')]:
            for person in people:
                rows = [hrecords[(prefix+str(seed),person)] for seed in SEEDS]
                vv, ee, cc, qq = {}, {}, {}, {}
                for key in metric_names:
                    xs = np.array([r[0][key] for r in rows])
                    vv[key] = float(xs.mean()) if np.isfinite(xs).all() else np.nan
                    ee[key] = all(r[1][key] for r in rows)
                    # Counts are minimum per-seed support, not summed pseudo-replicates.
                    cc[key] = min(r[2][key] for r in rows)
                    qq[key] = min(r[3][key] for r in rows)
                hrecords[(aggregate,person)] = (vv,ee,cc,qq)
        all_records[h] = hrecords
        for name, chunks in figraw.items():
            figure_arrays[name] = np.concatenate(chunks, axis=0)
    shape = (len(HORIZONS),len(METHODS),len(people),len(metric_names))
    values = np.full(shape,np.nan)
    eligible = np.zeros(shape,bool)
    sample_count = np.zeros(shape,np.int64)
    query_count = np.zeros(shape,np.int64)
    for hi,h in enumerate(HORIZONS):
        for mi,method in enumerate(METHODS):
            for pi,person in enumerate(people):
                row = all_records[h][(method,person)]
                values[hi,mi,pi] = [row[0][k] for k in metric_names]
                eligible[hi,mi,pi] = [row[1][k] for k in metric_names]
                sample_count[hi,mi,pi] = [row[2][k] for k in metric_names]
                query_count[hi,mi,pi] = [row[3][k] for k in metric_names]
    np.savez_compressed(OUT/'evidence/motion_person.npz', horizons=np.asarray(HORIZONS), methods=np.asarray(METHODS),
                        people=np.asarray(people), metric_names=np.asarray(metric_names), values=values,eligible=eligible,
                        sample_count=sample_count, query_count=query_count)
    np.savez_compressed(OUT/'evidence/motion_figures.npz', **figure_arrays)
    with (OUT/'evidence/motion_person.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['horizon_steps','method','person','metric','value','eligible_for_comparison','sample_support','query_support'])
        for hi,h in enumerate(HORIZONS):
            for mi,method in enumerate(METHODS):
                for pi,person in enumerate(people):
                    for ki,key in enumerate(metric_names):
                        x = values[hi,mi,pi,ki]
                        writer.writerow([h,method,person,key,format(x,'.17g') if np.isfinite(x) else '',int(eligible[hi,mi,pi,ki]),sample_count[hi,mi,pi,ki],query_count[hi,mi,pi,ki]])
    summary = {'schema':'hvmf.gru_mdn.motion_aggregation.v1','status':'COMPLETE','created_utc':now(),
               'protocol':'motion_metric_protocol.json','methods':list(METHODS),'people':people,
               'seed_aggregation':'scores averaged within person; all3 finite seeds required; no48-member ensemble',
               'metric_definition':'raw base/new features; ABS_ keys are participant scalar absolute discrepancies from same-query human; W1_ keys are within-participant sample distribution discrepancies',
               'bootstrap':{'replicates':2000,'seed':BOOT_SEED,'unit':'participant','interval':'descriptive95% percentile'},
               'horizons':{},'comparisons':{},'families':{},'runtime_seconds':time.monotonic()-start,
               'event_support':'evidence/motion_event_support.json','arrays':'evidence/motion_person.npz',
               'figure_arrays':'evidence/motion_figures.npz'}
    gru_i = METHODS.index('gru')
    discrepancy_keys = [k for k in metric_names if k.startswith(('ABS_','W1_'))]
    for hi,h in enumerate(HORIZONS):
        hs = {'primary':h in HORIZONS[:4],'methods':{}}
        for mi,method in enumerate(METHODS):
            stats = {}
            for ki,key in enumerate(metric_names):
                st = statistics(values[hi,mi,:,ki])
                st['eligible_participants'] = int(eligible[hi,mi,:,ki].sum())
                st['supported'] = st['eligible_participants']>=12
                stats[key] = st
            hs['methods'][method] = {'metrics':stats}
        summary['horizons'][str(h)] = hs
        summary['comparisons'][str(h)] = {}
        for ref in ('world_ar2','world_ar1','donor_world','local_fixed','local_speed','det'):
            ri = METHODS.index(ref)
            summary['comparisons'][str(h)][ref] = {
                key:paired(values[hi,gru_i,:,metric_names.index(key)], values[hi,ri,:,metric_names.index(key)],
                           eligible[hi,gru_i,:,metric_names.index(key)], eligible[hi,ri,:,metric_names.index(key)],people)
                for key in discrepancy_keys}
        if h in (24,100):
            families = {}
            for family, spec in protocol['families'].items():
                evidence = {key:summary['comparisons'][str(h)]['world_ar2'][key] for key in spec['required']}
                families[family] = {'status':classify_family(evidence),'required':evidence,
                                    'role':'primary process evidence' if h==24 else 'long-horizon supplement',
                                    'no_absolute_equivalence_claim':True}
            summary['families'][str(h)] = families
    save(OUT/'motion_realism_metrics.json',summary)
    groups = {
        'direction_dynamics_metrics.json':lambda k:any(x in k for x in ('direction','heading','curvature','lateral','turn_','reversal')),
        'low_speed_metrics.json':lambda k:any(x in k for x in ('low','dwell','recovery','restricted_exit','ends_low')),
        'temporal_dependence_metrics.json':lambda k:any(x in k for x in ('acf','psd','corr','drift_','fully_generated','sign_switch','complete_acceleration','complete_deceleration','acceleration_complete','deceleration_complete')),
    }
    for filename, choose in groups.items():
        subset = {k:v for k,v in summary.items() if k not in ('horizons','comparisons')}
        subset['horizons'] = {h:{'primary':row['primary'],'methods':{m:{'metrics':{k:v for k,v in mr['metrics'].items() if choose(k)}} for m,mr in row['methods'].items()}} for h,row in summary['horizons'].items()}
        subset['comparisons'] = {h:{m:{k:v for k,v in row.items() if choose(k)} for m,row in refs.items()} for h,refs in summary['comparisons'].items()}
        save(OUT/filename,subset)
    save(OUT/'evidence/motion_event_support.json',{'schema':'hvmf.motion_event_support.v1','horizons':event_support,
         'counts_are_independent_people':False,'minimum':'5 eligible events from3 distinct queries/person;12 paired persons'})
    save(OUT/'evidence/motion_score_receipt.json',{'status':'COMPLETE','utc':now(),'seconds':time.monotonic()-start,
         'horizons':list(HORIZONS),'methods':list(METHODS),'persons':len(people),'metrics':len(metric_names),
         'arrays':binding(OUT/'evidence/motion_person.npz'),'old_baseline_modified':False,
         'fitted_models':0,'generated_trajectories':0,'synthetic_aggregation_validation':validation})
    print('MOTION_SCORING_COMPLETE',len(metric_names),'metrics',time.monotonic()-start,flush=True)


def independent_verification():
    """Read-only checks using explicit differences and empirical CDF integrals."""
    with np.load(OUT/'evidence/motion_person.npz',allow_pickle=False) as ar:
        hs=ar['horizons'].tolist();ms=ar['methods'].tolist();ps=ar['people'].tolist();ks=ar['metric_names'].tolist()
        vals=ar['values'];eligible=ar['eligible'];samples=ar['sample_count'];queries=ar['query_count']
    checks={};errors=[]
    def check(name,condition,error=0.):
        if not bool(condition):
            raise AssertionError((name,error))
        checks[name]=True;errors.append(float(error))
    check('array_shape',vals.shape==(6,14,22,300) and eligible.shape==vals.shape)
    check('finite_eligible',np.isfinite(vals[eligible]).all())
    for prefix,aggregate in [('gru_seed','gru'),('det_seed','det')]:
        rows=vals[:,[ms.index(prefix+str(seed)) for seed in SEEDS]]
        expected=rows.mean(axis=1)
        actual=vals[:,ms.index(aggregate)]
        check('seed_person_average_'+aggregate,np.array_equal(expected,actual,equal_nan=True))
        ee=eligible[:,[ms.index(prefix+str(seed)) for seed in SEEDS]].all(axis=1)
        check('all_seed_support_'+aggregate,np.array_equal(eligible[:,ms.index(aggregate)],ee))
    def empirical_w1(x,y):
        x=np.sort(np.asarray(x).ravel());y=np.sort(np.asarray(y).ravel())
        x=x[np.isfinite(x)];y=y[np.isfinite(y)]
        knots=np.unique(np.concatenate((x,y)))
        if len(knots)<2:return 0.
        fx=np.searchsorted(x,knots[:-1],side='right')/len(x)
        fy=np.searchsorted(y,knots[:-1],side='right')/len(y)
        return float(np.sum(np.diff(knots)*np.abs(fx-fy)))
    for h in (24,100):
        with np.load(BASE/f'evidence/predictions/h{h:03d}.npz',allow_pickle=False) as ar:
            hist=ar['history'];truth=ar['truth'];person=ar['person'];qids=ar['query_id'];ar2=ar['pred__world_ar2']
        current={'human':truth[:,None],'world_ar2':ar2}
        for seed in SEEDS:
            with np.load(OUT/'predictions'/f'seed{seed}.npz',allow_pickle=False) as ar:
                lookup={str(q):i for i,q in enumerate(ar['query_id'])};idx=np.array([lookup[str(q)] for q in qids])
                current['gru_seed'+str(seed)]=ar['paths'][idx,:,:h]
        signal_cache={}
        for method,future in current.items():
            hh=np.broadcast_to(hist[:,None],(len(hist),future.shape[1],21,2))
            full=np.concatenate((hh,future),axis=2)
            vv=np.diff(full,axis=2)/.1;aa=np.diff(vv,axis=2)/.1;jj=np.diff(aa,axis=2)/.1
            speed=np.sqrt(np.sum(vv[:,:,20:]**2,axis=-1));acceleration=np.sqrt(np.sum(aa[:,:,19:]**2,axis=-1));jerk=np.sqrt(np.sum(jj[:,:,18:]**2,axis=-1))
            low=np.sqrt(np.sum((full[:,:,3:]-full[:,:,:-3])**2,axis=-1))[:,:,18:]/.3<=.05
            signal_cache[method]=speed
            explicit={'speed_mean':speed.mean(axis=2),'acceleration_mean':acceleration.mean(axis=2),
                      'jerk_mean':jerk.mean(axis=2),'low_occupancy':low.mean(axis=2),
                      'seam_jerk':jerk[:,:,0],
                      'seam_velocity_change':np.linalg.norm(vv[:,:,20]-vv[:,:,19],axis=-1)}
            for key,arr in explicit.items():
                expected=np.array([arr[person==p].mean(axis=1).mean() for p in ps])
                actual=vals[hs.index(h),ms.index(method),:,ks.index(key)]
                err=float(np.max(np.abs(expected-actual)))
                check(f'independent_derivative_{h}_{method}_{key}',err<1e-11,err)
        for p in ps[:2]:
            pi=ps.index(p);mask=person==p
            for method in ('world_ar2','gru_seed1701','gru_seed1702','gru_seed1703'):
                expected=empirical_w1(signal_cache[method][mask],signal_cache['human'][mask])
                actual=vals[hs.index(h),ms.index(method),pi,ks.index('W1_speed')]
                check(f'independent_ecdf_w1_{h}_{method}_{p}',abs(expected-actual)<1e-12,abs(expected-actual))
    summary=read(OUT/'motion_realism_metrics.json')
    ix=np.random.default_rng(BOOT_SEED).integers(0,22,(2000,22))
    for h,key in [(24,'W1_speed'),(24,'ABS_speed_direction_joint_total_variation'),(100,'W1_speed')]:
        hi,ki=hs.index(h),ks.index(key)
        valid=eligible[hi,ms.index('gru'),:,ki]&eligible[hi,ms.index('world_ar2'),:,ki]
        delta=vals[hi,ms.index('gru'),:,ki]-vals[hi,ms.index('world_ar2'),:,ki]
        delta=np.where(valid,delta,np.nan)
        draw=delta[ix];count=np.isfinite(draw).sum(axis=1)
        boot=np.nansum(draw,axis=1)/count
        ci=np.quantile(boot[np.isfinite(boot)],[.025,.975])
        stored=summary['comparisons'][str(h)]['world_ar2'][key]
        err=float(np.max(np.abs(ci-stored['ci95'])))
        check(f'independent_bootstrap_{h}_{key}',err<1e-12 and int(valid.sum())==stored['paired_participants'],err)
    check('historical_baseline_seal',check_baseline()['status']=='PASS_READ_ONLY_INTEGRITY')
    return {'status':'PASS','checks_passed':len(checks),'checks':checks,'max_numerical_error':max(errors),
            'read_only':True,'refitted_models':0,'generated_trajectories':0}


if __name__=='__main__':
    if '--verify' in sys.argv:
        # Verification is read-only even on failure.
        print(json.dumps(clean(independent_verification()),indent=2,allow_nan=False))
    else:
        try:
            run()
        except Exception:
            save(OUT/'evidence/motion_score_failure.json',{'utc':now(),'status':'INCOMPLETE_EXECUTION','traceback':traceback.format_exc()})
            raise
