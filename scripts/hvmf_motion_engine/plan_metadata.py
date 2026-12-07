"""Plan-aware serialization only; never modifies generated increments or results."""
from bisect import bisect_right
import json
import math

SPEED_SEMANTICS = 'terminal_three_0.3s_chord_windows_plus_Q95_path_cap'
DISPLAY_KEYS = ('description', 'phaseLabel', 'plannedDirectionX', 'plannedDirectionZ',
                'hasPlannedDirection', 'plannedHeadingDegrees', 'plannedSegmentDistance',
                'nominalGeometricMeanSpeed')


def path_cap(request, reference):
    center = (request['speedLow'] + request['speedHigh']) / 2
    cell = bisect_right(reference['chord_tertile_edges'], center)
    return request['speedHigh'] + reference['cells'][str(cell)]['gap_window_q95']


def apply_plan_metadata(clip, plan, plan_binding, reference):
    for task in clip['tasks']:
        index = int(task['taskId'].removeprefix('task'))
        revisions = [r for r in plan['requests'] if r['taskIndex'] == index]
        first, last = revisions[0], revisions[-1]
        assert [task['targetX'], task['targetZ']] == first['target']
        assert task['deadlineTime'] == last['deadlineTick'] * .1
        task.update({key: first[key] for key in DISPLAY_KEYS if key in first})
        task['description'] = first.get('description', first['requestId'])
        task.update(terminalPathCap=path_cap(first, reference), hasTerminalPathCap=True,
                    outcomeTerminalPathCap=path_cap(last, reference),
                    speedSemantics=SPEED_SEMANTICS)
    for update in clip['updates']:
        index = int(update['taskId'].removeprefix('task'))
        revision = next(r for r in plan['requests'] if r['taskIndex'] == index
                        and r['visibleTick'] * .1 == update['time'])
        update.update(description=revision.get('description', revision['requestId']),
                      terminalPathCap=path_cap(revision, reference), hasTerminalPathCap=True,
                      hasSpatialTarget=True, hasSpeedTarget=True)
    history = [list(row) for row in plan['initialHistory']]
    for i, knot in enumerate(clip['knots']):
        if i:
            history.append([knot['dx'], knot['dz']])
        tail = history[-3:]
        knot['chordSpeed3'] = math.hypot(sum(r[0] for r in tail), sum(r[1] for r in tail)) / .3
        knot['pathSpeed3'] = sum(math.hypot(*r) for r in tail) / .3
    control = dict(plan.get('controlPlan', {}))
    control.update(planId=plan['planId'], planSha256=plan_binding['sha256'])
    control.setdefault('source', 'caller_supplied_structured_plan')
    control.setdefault('initialPosition', plan['initialPosition'])
    control.setdefault('speedSemantics', SPEED_SEMANTICS)
    clip.update(controlPlan=control, planSemantics=plan.get('planSemantics', SPEED_SEMANTICS),
                sourceUnits=plan.get('sourceUnits', 'L'), trainingSeed=plan['trainingSeed'],
                noiseSeed=plan['noiseSeed'],
                runtimeLaw='MCL7_HORIZON_VALID_UNPOOLED',
                lifecycle='ordinary_stream_deadline_then_explicit_next_request',
                modelLabelSemantics='MCL8 ordinary stream reuses the selected MCL7 law; event expiry release is a separate interface.')
    if 'preferredViewHeading' in plan:
        clip['preferredViewHeading'] = plan['preferredViewHeading']
    provenance = json.loads(clip['provenance'])
    provenance['serialization'] = 'plan_metadata.py; no model-output alteration'
    clip['provenance'] = json.dumps(provenance, ensure_ascii=False)
    return clip
