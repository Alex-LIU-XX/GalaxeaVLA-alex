#!/usr/bin/env python3
import json, subprocess, sys, time
from pathlib import Path

ART = Path('/mnt/data/GraspVLA-playground/smoke/GalaxeaVLA__dlc_eval_full__20261222')
JOBS = sys.argv[1:] or ['dlc1vo4q2z4jerx5', 'dlc7qn8jv2rr87s5']
LOG = ART / 'submissions' / 'monitor.log'
terminal = {'Succeeded', 'Failed', 'Stopped'}
while True:
    statuses = {}
    for j in JOBS:
        p = subprocess.run(['dlc','-e','pai-dlc.cn-beijing.aliyuncs.com','-r','cn-beijing','get','job',j,'--show_detail'], capture_output=True, text=True, timeout=60)
        txt = p.stdout
        idx = txt.find('{')
        if idx < 0:
            statuses[j] = 'UNKNOWN'
            continue
        try:
            d = json.loads(txt[idx:])
            statuses[j] = d.get('Status', 'UNKNOWN')
        except Exception as e:
            statuses[j] = f'PARSE_ERR:{e}'
    line = time.strftime('%F %T') + ' ' + ' '.join(f'{j}={s}' for j, s in statuses.items())
    print(line, flush=True)
    with LOG.open('a') as f:
        f.write(line + '\n')
    if all(s in terminal for s in statuses.values()):
        break
    time.sleep(120)
