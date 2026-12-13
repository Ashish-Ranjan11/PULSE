"""Build, stage, commit and push the local PULSE research release, without force-pushing."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
REMOTE = 'Ashish-Ranjan11/PULSE'
MAX_FILE = 25 * 1024 * 1024
MAX_TOTAL = 100 * 1024 * 1024


def git(*args, capture=False):
    result = subprocess.run(['git', *args], check=True, text=True,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def candidates():
    paths=set()
    for path in ('README.md','requirements.txt','pyproject.toml','setup.py','setup.cfg','pulse.py','.gitignore','LICENSE','LICENSE.md'):
        p=Path(path)
        if p.is_file(): paths.add(p)
    for directory in ('src','scripts','tests'):
        paths.update(p for p in Path(directory).rglob('*.py') if '__pycache__' not in p.parts)
    for p in Path('docs').rglob('*'):
        if p.is_file() and (p.suffix in {'.svg','.png','.html','.json','.css','.js','.md'} or p.name=='.nojekyll'):
            paths.add(p)
    # Only research model artifacts, not entire ignored directories.
    for p in Path('models').rglob('*'):
        if p.is_file() and p.suffix in {'.txt','.json','.joblib','.pkl','.ubj'} and not any(x.startswith('.') for x in p.parts):
            paths.add(p)
    for p in Path('benchmarks').rglob('*'):
        if not p.is_file() or len(p.parts)<3: continue
        if any('smoke' in x for x in p.parts) or p.parts[1] in ('stage6c','stage6h'): continue
        if p.name in {'metrics.json','offline_metrics.json','sessions.csv','model_manifest.json','size_advantage.txt'}:
            paths.add(p)
    for run in ('bot_20261213_235153','bot_20261214_001901','play_20261213_235853'):
        for name in ('server.json','gameplay_metrics.json','interpolation_metrics.json'):
            p=Path('benchmarks/stage6c')/run/name
            if p.is_file(): paths.add(p)
    return sorted(p for p in paths if not p.is_symlink() and p.is_file())


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--push',action='store_true',help='Commit and push after preflight'); a=ap.parse_args()
    remote=git('remote','get-url','origin',capture=True)
    normalized=remote.rstrip('/').removesuffix('.git')
    if normalized not in (f'https://github.com/{REMOTE}',f'git@github.com:{REMOTE}',f'ssh://git@github.com/{REMOTE}'):
        raise SystemExit('Unexpected origin. No changes staged.')
    if git('branch','--show-current',capture=True)!='main':
        raise SystemExit('Expected local main branch. No changes staged.')
    if git('diff','--cached','--name-only',capture=True):
        raise SystemExit('There are already staged changes. Review them before running this release script.')
    for path in ('scripts/live_arena.py','scripts/launch_arena.py','src/native_policy.py','src/compact_protocol.py','benchmarks/stage6g/size_advantage.txt','benchmarks/stage6g/model_manifest.json','models/stage5/native/manifest.json','models/stage5/native/absolute.txt','models/stage5/native/advantage.txt','models/stage5/native/quantile.txt'):
        if not Path(path).is_file(): raise SystemExit(f'Required release artifact missing: {path}')
    subprocess.run([sys.executable,'-m','scripts.pulse_observatory','--build'],check=True)
    paths=candidates(); total=0
    for p in paths:
        size=p.stat().st_size
        if size>MAX_FILE:
            raise SystemExit(f'File exceeds release size limit: {p} ({size:,} bytes). Review before publishing.')
        total+=size
        if p.suffix in ('.py','.json','.md','.html','.txt','.csv'):
            # Reject common credential formats; not a comprehensive secret scanner.
            content=p.read_bytes()
            if any(marker in content for marker in (b'-----BEGIN '+b'PRIVATE KEY-----',b'-----BEGIN '+b'OPENSSH PRIVATE KEY-----',b'-----BEGIN '+b'RSA PRIVATE KEY-----')):
                raise SystemExit(f'Potential private key in {p}')
            # Remove local machine paths from any benchmark metadata before release, not silently here.
            if p.parts[0] in ('benchmarks','docs') and b'/Users/' in content:
                raise SystemExit(f'Local filesystem path in {p}; review/redact before publishing.')
    if total>MAX_TOTAL: raise SystemExit(f'Release selection exceeds {MAX_TOTAL:,} bytes; review large artifacts.')
    print(f'\nSelected {len(paths)} files / {total/1024/1024:.2f} MiB (existing and new).',flush=True)
    for p in paths: print(f'  {p}')
    if not a.push:
        print('\nPreview only. Review the selection, then run with --push. Nothing staged or pushed.')
        return
    git('fetch','origin','main')
    if subprocess.run(['git','merge-base','--is-ancestor','origin/main','HEAD']).returncode!=0:
        raise SystemExit('Remote main has changes missing locally. Resolve divergence first; no force-push.')
    # Stage explicit allowlist only. -f permits selected small model/benchmark artifacts intentionally.
    for i in range(0,len(paths),50):
        git('add','-f','--',*[str(p) for p in paths[i:i+50]])
    git('diff','--cached','--stat')
    if git('diff','--cached','--name-only',capture=True):
        git('commit','-m','feat: release adaptive UDP netcode, compact ML controllers and observatory')
    else: print('No new staged changes; checking push status.')
    git('push','origin','main')
    local=git('rev-parse','HEAD',capture=True)
    upstream=git('ls-remote','origin','refs/heads/main',capture=True).split()[0]
    if local!=upstream: raise SystemExit('Push verification failed: local and remote heads differ.')
    print(f'\nPULSE RELEASE VERIFIED\nCommit: {local}\nhttps://github.com/{REMOTE}',flush=True)

if __name__=='__main__': main()
