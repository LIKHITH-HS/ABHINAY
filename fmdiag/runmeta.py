"""Output-directory safety + run metadata, so forest and TabPFN results can never be mixed up."""
import json, os, platform, sys, time


def resolve_out(backend, out):
    out = out or ("results_tabpfn" if backend == "tabpfn" else "results_forest")
    base = os.path.basename(os.path.normpath(out))
    if backend == "tabpfn" and base == "results":
        sys.exit("refusing to write TabPFN output to 'results/' (holds the Random Forest stand-in results)")
    os.makedirs(out, exist_ok=True)
    meta = os.path.join(out, "meta.json")
    if os.path.exists(meta):
        old = json.load(open(meta)).get("backend")
        if old and old != backend:
            sys.exit(f"{out}/ already holds '{old}' results; refusing to write '{backend}' results there")
    return out


def write_meta(out, script, args, backend):
    meta = os.path.join(out, "meta.json")
    d = json.load(open(meta)) if os.path.exists(meta) else {}
    info = dict(backend=backend, python=sys.version.split()[0], platform=platform.platform())
    for pkg in ("tabpfn", "torch", "numpy", "pandas", "scikit-learn", "scipy"):
        try:
            from importlib import metadata
            info[pkg] = metadata.version(pkg)
        except Exception:
            info[pkg] = None
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["cuda_available"] = None
    d.update(info)
    d.setdefault("runs", {})[script] = dict(args=vars(args), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(d, open(meta, "w"), indent=2, default=str)
