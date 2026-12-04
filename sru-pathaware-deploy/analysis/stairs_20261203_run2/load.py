import csv, numpy as np, json, os
SESS = os.path.expanduser('~/nav_logs/session_20261203_103342_stairs_down')
def load():
    rows = list(csv.DictReader(open(os.path.join(SESS,'trajectory.csv'))))
    cols = list(rows[0].keys())
    d = {}
    for c in cols:
        vals = []
        for r in rows:
            v = r[c].strip()
            if v == '':
                vals.append(np.nan)
            else:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(v)
        arr = np.array(vals, dtype=object if any(isinstance(x,str) for x in vals) else float)
        d[c] = arr
    d['t'] = d['epoch_sec'] - d['epoch_sec'][0]
    return d, rows
