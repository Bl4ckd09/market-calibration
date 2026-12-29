"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import __future__
import ast
import math
from pathlib import Path
from types import SimpleNamespace


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, **env):
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in names.split()]
    exec(compile(tree, path, 'exec', __future__.annotations.compiler_flag), env)
    return SimpleNamespace(**env)


def calibration(mutant):
    import numpy as np
    lib = extract('calibrate.py', 'logit loss_gain', np=np)

    def gain(price):
        p = np.array([price])
        if mutant:
            p = np.clip(p, .005, .995)
        delta, _ = lib.loss_gain(p, np.array([1]), 0., 0.)
        return delta.item()

    return dict(interior_gain=math.isclose(gain(.25), math.log(2)),
                unclipped_raw_gain=math.isclose(gain(.001), math.log(500)))


result = calibration(mutant)
print(json.dumps(result, allow_nan=False))
