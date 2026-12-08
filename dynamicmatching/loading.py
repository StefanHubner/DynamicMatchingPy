from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from datasets import load_dataset
from huggingface_hub import snapshot_download

from .deeplearning import SinkhornGeneric
from .specs import specs


def load_data(name, dev):
    # 2026-10-02: Reuse HF_TOKEN or the cached login without prompting again.
    repo = "StefanHubner/DivorceData"
    data = load_dataset(repo, "default", split=name, token=True)[0]
    data["annual_weddings"] = load_dataset(
        repo, "annual_weddings", split="train", token=True)[:]
    tPs = jax.device_put(jnp.asarray(data["p"]), dev)
    tQs = jax.device_put(jnp.asarray(data["q"]), dev)
    tMuHat = jax.device_put(jnp.asarray(data["couplings"]), dev)
    # Treat the demographic table as a combined-sex total, split equally.
    ee = jax.device_put(jnp.asarray(data["entryexit"]) / 2, dev)
    return tPs, tQs, tMuHat, ee, data


def checkpoint_dir(current):
    filenames = [f"theta{current}.npz", f"xi{current}.eqx"]
    return Path(snapshot_download("StefanHubner/DutchDivorce", allow_patterns=filenames,
                                  cache_dir=".hfcache"))


def load_model(current, dev, network_key, noload=False, checkpoint=None):
    (_, ndim, _, _, thetadim, theta0, _, _, net_tau, netdim,
     (_, nentry, _, _), _, _, _) = specs[current]
    outdim = netdim + 2 * ndim + 1 + nentry
    network = SinkhornGeneric(net_tau, ndim, outdim, netdim, key=network_key)
    if noload:
        theta = jnp.asarray(thetadim * [0.1] if theta0 is None else theta0, dtype=jnp.float32)
    else:
        directory = checkpoint if checkpoint is not None else checkpoint_dir(current)
        with np.load(directory / f"theta{current}.npz") as saved:
            theta = jnp.asarray(saved["theta"])
        if current == "MSentryunit" and theta.size == 10:
            # Older checkpoints fixed both matching log scales at zero.
            theta = jnp.concatenate((theta[:5], jnp.zeros_like(theta[:2]), theta[5:]))
        network = eqx.tree_deserialise_leaves(directory / f"xi{current}.eqx", network)
    return jax.device_put(theta, dev), network.with_params(jax.device_put(network.params, dev))
