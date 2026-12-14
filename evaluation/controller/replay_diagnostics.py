"""Offline analysis of Nick's target_recorder JSONL (recv_s, topic, data).
No ROS, robot clients or commands. Synthetic ideal position plant and fixed
identity optical-to-base transform: diagnostic geometry, NOT calibration.
The delivered controller limits are kept. Reports why a latch occurs, including
candidate jump and desired-to-tool distance before the fault erases the proposal.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from liver_tracking.control.core import Target, Settings, Supervisor
from liver_tracking.control.preview_init import initialize_target
from liver_tracking.control.feedback_contract import FeedbackSnapshot

ROOT = Path(__file__).resolve().parent


def load_messages(path, topic):
    records = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row['topic'] != topic:
            continue
        t = float(row['recv_s'])
        if not np.isfinite(t) or t <= 0:
            raise ValueError('Invalid receipt time')
        records.append((t, row['data']))
    if not records or any(b[0] < a[0] for a,b in zip(records, records[1:])):
        raise ValueError('Need a nonempty chronological stream for this topic')
    return records


def replay(records, config, tail_s=1.0, truth=None, policy="baseline"):
    """Replay a single target stream through the shared controller harness."""
    gen = replay_steps(records, config, tail_s, truth, policy)
    try:
        item = next(gen)
        while True:
            item = gen.send(None)
    except StopIteration as stop:
        return stop.value


def replay_steps(records, config, tail_s=1.0, truth=None, policy="baseline", start=None, end=None):
    """Generator form used by the offline two-arm coordinator.

    Yields one item per control tick: ``None`` before initialization, otherwise
    a dict with ``now``, ``decision``, ``tool`` and ``hold`` (a callable that
    returns a core HOLD decision). The caller may send back a replacement
    decision, which must come from ``hold``; a coordinator can only withhold
    motion, never add it. Returns (rows, summary) like ``replay``.
    """
    if policy not in ("baseline", "review", "quarantine", "settle"):
        raise ValueError("Unknown offline replay policy")
    if not records or not np.isfinite(tail_s) or tail_s < 0:
        raise ValueError('Missing stream or invalid tail duration')
    cfg = dict(config)
    cfg['mode'] = 'continuous'  # matches V5 vision mode
    s = Settings(**{k:v for k,v in cfg.items() if k in Settings.__dataclass_fields__})
    s.check()
    dt = 1/float(cfg['control_hz'])
    radius = float(cfg['workspace_radius_about_start_m'])
    max_error = float(cfg['max_allowed_tracking_error_m'])
    if not (0 < dt <= .05 and 0 < radius <= .1 and np.isfinite(max_error) and max_error > 0):
        raise ValueError('Invalid replay settings')
    start = records[0][0] if start is None else float(start)
    end = records[-1][0] + tail_s if end is None else float(end)
    count = int(np.ceil((end-start)/dt))+1
    if count > 500000:
        raise ValueError('Replay too long; split recording into shorter chronological segments')
    latest = None; parse_error = None; idx = 0; sup = None; tool = None
    rows = []; fault = None; events = []; previous_state = None
    review = None
    I = np.eye(4); frames = {'left_optical','world', cfg['arm']+'_base'}
    for tick in range(count):
        now = start+tick*dt
        before_idx = idx
        while idx < len(records) and records[idx][0] <= now + 1e-9:
            try:
                latest = Target.from_json(records[idx][1]); parse_error = None
                if latest.source != 'vision' or latest.frame not in frames:
                    raise ValueError('Expected supported vision frame')
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as e:
                latest = None; parse_error = str(e)
            idx += 1
        if sup is None:
            if latest is None:
                yield None
                continue
            try:
                tool = latest.position + np.array([0.,0.,.005])
                p0, offset = initialize_target(latest, tool, now, now, I, I, s, float(cfg['max_initial_offset_m']))
            except ValueError:
                yield None
                continue
            s.lower = tuple(np.minimum(tool,p0)-radius); s.upper = tuple(np.maximum(tool,p0)+radius)
            sup = Supervisor(s,offset); sup.identity = latest.target_id
            sup.last_seq=latest.seq; sup.last_stamp=latest.stamp; sup.last_position=p0.copy(); sup.last_packet=latest
            sup.window.append(p0.copy())
            if policy == "review":
                from liver_tracking.control.offline_recovery import RecoveryReview
                review = RecoveryReview(sup, latest)
            elif policy == "quarantine":
                from liver_tracking.control.offline_quarantine import QuarantineReview
                review = QuarantineReview(sup, latest)
            elif policy == "settle":
                from liver_tracking.control.offline_settle import SettleReview
                review = SettleReview(sup, latest, dwell_s=float(cfg.get('settle_dwell_s', 1.0)),
                                      min_samples=int(cfg.get('settle_min_samples', 8)))
        # Feed the same platform-independent core using an explicitly synthetic state.
        pose = I.copy(); pose[:3,3] = tool
        fb = FeedbackSnapshot.from_dict(dict(base_frame=cfg['arm']+'_base', stamp_s=now,
                                            tool_in_base=pose, world_from_base=I))
        measured, stamp = fb.measured()
        jump = gap = error = None
        if latest is not None and latest.valid and latest.confidence >= s.min_confidence:
            error = float(np.linalg.norm(latest.position+sup.offset-tool))*1000
            if latest.seq > sup.last_seq and sup.last_position is not None:
                jump=float(np.linalg.norm(latest.position-sup.last_position))*1000
                gap=latest.stamp-sup.last_stamp
        if latest is not None and latest.target_id != sup.identity:
            d = sup.fail('target identity changed; restart/reselect required')
        elif parse_error:
            if review:
                review.chain_ok = False
                if policy in ("quarantine", "settle"): review.samples.clear()
            d = sup.invalidate('malformed perception message: '+parse_error)
        elif review:
            d = review.step(latest, measured[:3,3], stamp, now, dt, I, max_error, idx-before_idx)
        else:
            d = sup.step(latest, measured[:3,3], stamp, now, dt, I, I)
        if d.desired is not None and np.linalg.norm(d.desired-tool)>max_error:
            d = sup.fail('following discrepancy exceeds configured bound')
        holds = []
        def hold(reason, _sup=sup, _holds=holds):
            h = _sup.invalidate(reason); _holds.append(h); return h
        override = yield dict(now=now, decision=d, tool=tool.copy(), hold=hold, supervisor=sup)
        if override is not None:
            if not any(override is h for h in holds) or override.command is not None:
                raise ValueError('Coordinator may only substitute a HOLD from hold()')
            d = override
        reference_error = float(np.linalg.norm(truth(now)+sup.offset-tool))*1000 if truth is not None else None
        fresh_error = error if latest is not None and -s.future_tolerance <= now-latest.stamp <= s.max_age else None
        step = float(np.linalg.norm(d.command-tool))*1000 if d.command is not None else 0.0
        row = dict(elapsed_s=now-start,state=d.state,reason=d.reason,
                   reference_error_mm=reference_error, fresh_estimate_error_mm=fresh_error, ideal_servo_step_mm=step,
                   target_id=latest.target_id if latest else None, seq=latest.seq if latest else None,
                   acquisition_stamp_s=latest.stamp if latest else None,
                   candidate_jump_mm=jump, acquisition_gap_s=gap, candidate_following_error_mm=error,
                   jump_threshold_mm=s.jump_limit*1000, following_threshold_mm=max_error*1000)
        if d.state != previous_state:
            events.append(dict(row)); previous_state=d.state
        if d.state == 'FAULT' and fault is None:
            fault=dict(row)
        rows.append(row)
        if d.command is not None:
            tool=d.command.copy()  # ideal synthetic servo, not hardware feedback
    if not rows:
        raise ValueError('No fresh valid initialization observation')
    states=Counter(r['state'] for r in rows)
    return rows,dict(evidence='offline ideal servo; synthetic identity frames; not calibrated or hardware tested',
                     mode='continuous', policy=policy, state_samples=dict(states), first_fault=fault,
                     reviewed_stale_anchors=review.anchor_reviews if review else 0,
                     lag_hold_ticks=review.lag_hold_ticks if review else 0,
                     quarantine_entries=getattr(review,"entries",0), quarantine_ticks=getattr(review,"ticks",0),
                     quarantine_recoveries=getattr(review,"recoveries",0), quarantine_active_end=getattr(review,"active",False),
                     settle_reanchors=getattr(review,"reanchors",0), reanchor_events=getattr(review,"reanchor_events",[]),
                     state_transitions=events, input_messages=len(records),
                     thresholds_unchanged=(s.jump_limit == .015 and max_error == .04 and s.stability_radius == .002), motion_authorized=False)


def demo_records(topic='/liver_tracking/target', scenario='dropout'):
    result=[]
    for k in range(41):
        t=10.+k*.1
        pos=np.array([.0005*k*.1,0,.1])
        valid=not (10<=k<16) if scenario=='dropout' else True
        if scenario=='jump' and k>=20:
            pos[0]+=.02
        if scenario=='following' and k>=4:
            pos += .006*(min(k,9)-3)
        target=Target(pos,t,'left_optical','demo_target',k,valid=valid)
        result.append((t,target.to_json()))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--messages',type=Path)
    src.add_argument('--demo',choices=['dropout','jump','following'])
    ap.add_argument('--topic',default='/liver_tracking/target')
    ap.add_argument('--config',type=Path,default=ROOT.parents[1]/'configs/control/controller.json')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--policy',choices=['baseline','review','quarantine','settle'],default='baseline',help='Offline-only recovery experiment; baseline unchanged')
    a=ap.parse_args()
    records=load_messages(a.messages,a.topic) if a.messages else demo_records(a.topic,a.demo)
    rows,summary=replay(records,json.loads(a.config.read_text()),policy=a.policy)
    summary['input']=str(a.messages) if a.messages else 'synthetic '+a.demo
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    with (a.out/'diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in summary.items() if k!='state_transitions'},indent=2))

if __name__=='__main__':
    main()
