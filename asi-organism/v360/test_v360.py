"""THACO v36.0 — Option 2: Combined RSI + New Physical/Relational Skills on 30 ARC-AGI-2 Tasks."""
import hashlib, json, os, pathlib, subprocess, sys, tempfile, time
sys.dont_write_bytecode = True
import numpy as np

P = pathlib.Path(__file__).resolve().parent
ROOT = P.parent.parent
RSI_DIR = ROOT.parent / 'thaco-rsi-engine'
V24 = P.parent / 'v24'
V330 = P.parent / 'v330'
V340 = P.parent / 'v340'
for d in (V330, V340, P):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from arc_v36_skills import V36_SKILLS
from arc_execution_guided import execution_guided_solve
from thaco_v33_bridge import MerkleRufloLedger

RUFLO_BIN = pathlib.Path('/home/antigravity/ruflo-tool/node_modules/.bin/ruflo')


def main():
    t0 = time.monotonic()

    # 1. Run thaco-rsi-engine (2 gens) to get baseline RSI solved IDs
    env = os.environ.copy()
    env['PATH'] = f"{pathlib.Path(sys.executable).parent}:{env.get('PATH', '')}"
    with tempfile.TemporaryDirectory(prefix='thaco-v360-') as td:
        td_p = pathlib.Path(td)
        rsi_proc = subprocess.run(
            [
                sys.executable, 'thaco_rsi_evolver.py',
                '--goal', 'ARC-AGI-2 compositional grid reasoning',
                '--decree-level', '4',
                '--generations', '2',
                '--arc-dir', str(V24 / 'data/arc'),
                '--db', str(td_p / 'rsi.sqlite'),
                '--state', str(td_p / 'rsi.json'),
                '--reset-state',
                '--answers-json', json.dumps({
                    'domain': 'arc', 'tradeoff': 'accuracy',
                    'promotion_autonomy': 'sandboxed_working_auto',
                    'compute_mode': 'deterministic', 'stop_budget': 'quick',
                }),
            ],
            cwd=str(RSI_DIR), env=env, capture_output=True, text=True, check=True,
        )
        rsi_res = json.loads(rsi_proc.stdout)
        rsi_solved = set(rsi_res['best_arc_solved_ids'])

        # 2. Evaluate V36_SKILLS + execution_guided_solve across all 30 tasks (strictly one-shot)
        manifest = json.loads((V24 / 'data/arc-manifest.json').read_text())
        v36_solved = set()
        v36_rules = {}
        for name, record in manifest['tasks'].items():
            tid = name.replace('.json', '')
            raw = (V24 / 'data/arc' / name).read_bytes()
            assert hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest() == record['git_blob']
            task = json.loads(raw)
            ex = [(np.array(p['input'], dtype=int), np.array(p['output'], dtype=int)) for p in task['train']]

            matched_name, matched_fn = None, None
            for sname, sfn in V36_SKILLS.items():
                try:
                    if all((pred := sfn(a)).shape == b.shape and np.array_equal(pred, b) for a, b in ex):
                        matched_name, matched_fn = sname, sfn
                        break
                except Exception:
                    continue

            if matched_fn is not None:
                ok_all = True
                for p in task['test']:
                    pred = matched_fn(np.array(p['input'], dtype=int)).tolist()
                    if pred != p['output']:
                        ok_all = False
                if ok_all:
                    v36_solved.add(tid)
                    v36_rules[tid] = matched_name
            else:
                # Fallback to v340 execution_guided_solve
                guesses = [execution_guided_solve(task['train'], p['input']) for p in task['test']]
                if all(g[1] is not None and g[1] == p['output'] for g, p in zip(guesses, task['test'])):
                    v36_solved.add(tid)
                    v36_rules[tid] = guesses[0][0]

        union_solved = sorted(rsi_solved | v36_solved)
        report_core = {
            'subject': 'v360_option2_arc_expansion',
            'elapsed_sec': round(time.monotonic() - t0, 2),
            'n_tasks': len(manifest['tasks']),
            'rsi_baseline_solved': sorted(rsi_solved),
            'v36_new_solved': sorted(v36_solved - rsi_solved),
            'v36_rules': v36_rules,
            'total_solved': len(union_solved),
            'solve_rate': round(len(union_solved) / len(manifest['tasks']), 4),
            'total_solved_ids': union_solved,
        }
        science_ok = len(union_solved) > len(rsi_solved)
        ledger = MerkleRufloLedger(td_p / 'v360_vault.db')
        gate_out = ledger.record_and_gate('v360_option2_arc_expansion', report_core, science_ok)
        ledger.close()

    report = {**report_core, 'science_ok': bool(science_ok), **gate_out}

    if RUFLO_BIN.exists():
        subprocess.run(
            [str(RUFLO_BIN), 'memory', 'store', '-k', 'thaco:v360:option2', '--value',
             json.dumps({'total_solved': len(union_solved), 'new_solved': sorted(v36_solved - rsi_solved),
                         'decision': gate_out['ruflo_gate']['decision']})],
            cwd=str(ROOT), check=False,
        )

    out_dir = P / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'v360_option2.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
