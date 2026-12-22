"""Load course policies and rewards from a policy folder."""
import ast
import importlib.util
from pathlib import Path
import sys

from api import FORBIDDEN_CALLS, FORBIDDEN_MODULES

ROOT = Path(__file__).resolve().parents[1]


def check_policy_folder(folder):
    """Check policy source against the course's public-interface rules before loading it."""
    for file in sorted(folder.rglob("*.py")):
        for node in ast.walk(ast.parse(file.read_bytes(), filename=str(file))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in FORBIDDEN_CALLS):
                raise SystemExit(f"{file}, line {node.lineno}: policy code may not call {node.func.id}() "
                                 f"(see README section 4)")
            for name in names:
                if name.split(".")[0] in FORBIDDEN_MODULES:
                    raise SystemExit(f"{file}, line {node.lineno}: policy code may not import {name}; "
                                     f"use `import api` for the public interface (see README section 4)")


def policy_directory(folder):
    folder = Path(folder)
    if not folder.is_absolute() and not folder.is_dir():
        folder = ROOT / folder
    return folder.resolve()


def default_checkpoint(folder):
    filename = "baseline.pt" if policy_directory(folder) == ROOT / "baseline" else "policy.pt"
    return Path("runs") / filename


def load_module(folder, name):
    folder = policy_directory(folder)
    file = folder / f"{name}.py"
    if not file.is_file():
        raise SystemExit(f"File not found: {file}")
    check_policy_folder(folder)
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(f"{folder.name}_{name}", file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_policy_class(folder):
    """The class `Policy` of a policy folder."""
    return load_module(folder, "policy").Policy


def create_policy(policy_class, num_envs, weights=None):
    policy = policy_class(num_envs)
    if weights:
        if not hasattr(policy, "load"):
            raise SystemExit("This policy needs a load(path) method to load weights.")
        policy.load(weights)
    return policy
