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


def expression(path, line):
    node, = [n for n in ast.walk(ast.parse(Path(path).read_text()))
             if isinstance(n, (ast.Assign, ast.Expr)) and n.lineno == line]
    return compile(ast.Expression(node.value), path, 'eval')


def calibration(mutant):
    import numpy as np
    path = 'calibrate.py'
    logit = extract(path, 'logit', np=np).logit
    raw, delta = expression(path, 348), expression(path, 355)

    def gain(price):
        x = eval(raw, dict(logit=logit, p=np.array([price])))
        return eval(delta, dict(np=np, x=x, signed=-1, z=0)).item()

    return dict(interior_gain=math.isclose(gain(.5 if mutant else .25), math.log(2)),
                unclipped_raw_gain=math.isclose(gain(.001), math.log(500)))


result = calibration(mutant)
print(json.dumps(result, allow_nan=False))
