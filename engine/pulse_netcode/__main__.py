"""One entrypoint for PULSE."""
import sys

def main():
    args=sys.argv[1:]
    if not args or args[0] in ('-h','--help'):
        print('PULSE Netcode\n  python -m pulse_netcode demo [options]\n  python -m pulse_netcode validate [options]\n  python -m pulse_netcode report')
        return
    command=args[0]; sys.argv=[sys.argv[0]]+args[1:]
    if command=='demo':
        from .demo import main as run
    elif command=='validate':
        from .validate import main as run
    elif command=='report':
        import json
        from importlib.resources import files
        result=json.loads(files(__package__).joinpath('validation_summary.json').read_text())
        print('Matched-budget simulation (4 seeds; 4 receivers; 48 entities)')
        print('budget    mode      forward    ACK       mean error   P95 error   coverage')
        for r in result['summary']:
            print(f"{r['budget_kbps']:>4} kbps {r['policy']:>9} {r['forward_kbps']:>8.2f} {r['ack_kbps']:>8.2f} {r['mean_error_cm']:>10.2f} cm {r['p95_error_cm']:>9.2f} cm {r['coverage_pct']:>8.2f}%")
        return
    else: raise SystemExit('Unknown command. See python -m pulse_netcode --help')
    run()
if __name__=='__main__': main()
