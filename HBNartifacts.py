"""Identidade de experimentos e publicacao atomica dos seus artefatos."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import tempfile


def file_hash(path):
    digest = sha256()
    # As APIs internas tambem recebem DataFrames, sem serializa-los em CSV.
    import pandas as pd
    if isinstance(path, pd.DataFrame):
        digest.update(json.dumps(list(zip(path.columns, map(str, path.dtypes)))).encode("utf-8"))
        digest.update(pd.util.hash_pandas_object(path, index=True).to_numpy().tobytes())
        return digest.hexdigest()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def experiment_id(csv_file, **config):
    source = Path(__file__).resolve().parent
    code = {p.name: file_hash(p) for p in sorted(source.glob("*.py"))
            if not p.name.startswith("test_")}
    payload = {
        "data": file_hash(csv_file), "config": config, "code": code,
        "versions": {name: version(name) for name in
                     ("numpy", "pandas", "scipy", "scikit-learn", "pgmpy", "stepmix")}
    }
    return sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@contextmanager
def atomic_path(destination):
    """Substitui o destino somente depois de uma escrita bem-sucedida."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.",
                                     dir=destination.parent)
    os.close(fd)
    try:
        yield temporary
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(frame, destination, **kwargs):
    with atomic_path(destination) as temporary:
        frame.to_csv(temporary, index=False, **kwargs)


def save_model_bundle(model, destination, preprocessor=None):
    """Salva modelo e transformacoes. Pickle deve ser carregado so de fonte confiavel."""
    if not getattr(model, "state_mappings", None):
        raise ValueError("Modelo sem mapeamentos de treino; exportacao incompleta.")
    bundle = {"format_version": 1, "model": model,
              "versions": {name: version(name) for name in
                           ("numpy", "pandas", "scipy", "scikit-learn", "pgmpy", "stepmix")},
              "preprocessor": preprocessor if preprocessor is not None else
              getattr(model, "preprocessor", None)}
    with atomic_path(destination) as temporary:
        with open(temporary, "wb") as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)


def load_model_bundle(path):
    """Carrega apenas bundles locais confiaveis; pickle pode executar codigo."""
    with open(path, "rb") as stream:
        bundle = pickle.load(stream)
    if bundle.get("format_version") != 1:
        raise ValueError("Formato de bundle desconhecido.")
    model = bundle["model"]
    model.preprocessor = bundle["preprocessor"]
    return model


def publish_manifest(destination, files, **metadata):
    payload = {**metadata, "files": {Path(p).name: file_hash(p) for p in files}}
    with atomic_path(destination) as temporary:
        Path(temporary).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def manifest_matches(path, expected_id, expected_files):
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        files = manifest["files"]
        return (manifest["experiment_id"] == expected_id
                and set(files) == {Path(p).name for p in expected_files}
                and all(file_hash(Path(path).parent / name) == digest
                        for name, digest in files.items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False
