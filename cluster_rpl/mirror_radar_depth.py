"""Mirror compact study reports to a workstation; stop transfers after all contrasts."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def mirror(remote, output, shell):
    output.mkdir(parents=True, exist_ok=True)
    complete = output/'complete.json'
    if complete.exists():
        return
    subprocess.run(['rsync', '-rtc', '--timeout=30', '--include=analysis.md', '--include=live.md', '--include=*.json',
                    '--exclude=*', '-e', shell, remote.rstrip('/')+'/', str(output)+'/'], check=True)
    data = json.loads((output/'analysis.json').read_text())
    markdown = (output/'analysis.md').read_text()
    if (markdown.count('| complete | 25000 |') == 6 and 'awaiting' not in markdown
            and len(data['arms']) == 6 and len(data['comparisons']) == 4 and
            all(r['status'] == 'complete' and r['update'] == 25000 for r in data['arms'].values())):
        tmp = output/('.complete-'+str(os.getpid()))
        tmp.write_text(json.dumps({'status':'complete','report':'analysis.md'})+'\n')
        tmp.replace(complete)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('remote', help='rsync host and shared evidence directory')
    parser.add_argument('output', type=Path)
    parser.add_argument('--ssh', default='ssh -o BatchMode=yes -o ConnectTimeout=10')
    args = parser.parse_args()
    mirror(args.remote,args.output,args.ssh)
