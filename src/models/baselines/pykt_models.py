"""
Factory and initialization module for official pyKT baseline models:
DKT, DKVMN, SAKT, DeepIRT, AKT, simpleKT, QIKT, and SAINT.

Strictly instantiates models directly from the installed `pykt.models` package
without re-implementing architectures from scratch, ensuring 100% adherence to
official pyKT benchmarks. Synchronizes internal pyKT module-level `device`
globals across CUDA, Apple Silicon MPS, and CPU.
"""

from typing import Any, Dict, Optional
import importlib
import torch
import torch.nn as nn

import pykt.datasets.data_loader as p_dl
import pykt.models.utils as p_utils
from pykt.models.akt import AKT
from pykt.models.deep_irt import DeepIRT
from pykt.models.dkt import DKT
from pykt.models.dkvmn import DKVMN
from pykt.models.qikt import QIKT
from pykt.models.saint import SAINT
from pykt.models.sakt import SAKT
from pykt.models.simplekt import simpleKT

# Ensure KTDataset tensors are allocated on CPU RAM during DataLoader collation
p_dl.FloatTensor = torch.FloatTensor
p_dl.LongTensor = torch.LongTensor


SUPPORTED_PYKT_MODELS = (
    "dkt",
    "dkvmn",
    "sakt",
    "deep_irt",
    "akt",
    "simplekt",
    "qikt",
    "saint",
)

PYKT_QUE_LEVEL_MODELS = ("qikt",)

_PYKT_DEVICE_MODULES = (
    "pykt.models.utils",
    "pykt.models.init_model",
    "pykt.models.train_model",
    "pykt.models.evaluate_model",
    "pykt.models.dkt",
    "pykt.models.dkvmn",
    "pykt.models.deep_irt",
    "pykt.models.sakt",
    "pykt.models.saint",
    "pykt.models.akt",
    "pykt.models.simplekt",
    "pykt.models.qikt",
    "pykt.models.que_base_model",
)


def sync_pykt_device(device: torch.device) -> None:
    """
    Synchronize global `device` variables inside all relevant `pykt.models` submodules.

    Many official pyKT model modules cache `device = "cuda" if torch.cuda.is_available() else "cpu"`
    at import time and create intermediate masks/tensors on that hardcoded device. Updating every
    submodule attribute prevents CPU/MPS/multi-GPU device mismatch errors.
    """
    p_utils.device = device
    for mod_name in _PYKT_DEVICE_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "device"):
                setattr(mod, "device", device)
        except ImportError:
            continue


def _resolve_device(device: Optional[torch.device]) -> torch.device:
    if device is not None:
        return torch.device(device) if isinstance(device, str) else device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def init_pykt_baseline(
    model_name: str,
    model_config: Dict[str, Any],
    device: Optional[torch.device] = None,
    data_config: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """
    Instantiate an official Knowledge Tracing baseline directly from `pykt.models`.

    Supported models:
    - 'dkt': pykt.models.dkt.DKT
    - 'dkvmn': pykt.models.dkvmn.DKVMN
    - 'sakt': pykt.models.sakt.SAKT
    - 'deep_irt': pykt.models.deep_irt.DeepIRT
    - 'akt': pykt.models.akt.AKT
    - 'simplekt': pykt.models.simplekt.simpleKT
    - 'qikt': pykt.models.qikt.QIKT
    - 'saint': pykt.models.saint.SAINT
    """
    key = model_name.lower().strip()
    dev = _resolve_device(device)
    sync_pykt_device(dev)

    d_cfg = data_config or {}
    num_c = int(model_config.get("num_c", d_cfg.get("num_c", 865)))
    num_q = int(model_config.get("num_q", d_cfg.get("num_q", num_c)))
    max_concepts = int(model_config.get("max_concepts", d_cfg.get("max_concepts", 1)))
    seq_len = int(model_config.get("seq_len", d_cfg.get("maxlen", 200)))
    dropout = float(model_config.get("dropout", 0.2))
    emb_type = str(model_config.get("emb_type", "qid"))
    emb_path = str(model_config.get("emb_path", d_cfg.get("emb_path", "")))

    if key == "dkt":
        emb_size = int(model_config.get("emb_size", 128))
        model = DKT(
            num_c=num_c,
            emb_size=emb_size,
            dropout=dropout,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "dkvmn":
        dim_s = int(model_config.get("dim_s", model_config.get("emb_size", 128)))
        size_m = int(model_config.get("size_m", 50))
        model = DKVMN(
            num_c=num_c,
            dim_s=dim_s,
            size_m=size_m,
            dropout=dropout,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "deep_irt":
        dim_s = int(model_config.get("dim_s", model_config.get("emb_size", 128)))
        size_m = int(model_config.get("size_m", 50))
        model = DeepIRT(
            num_c=num_c,
            dim_s=dim_s,
            size_m=size_m,
            dropout=dropout,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "sakt":
        emb_size = int(model_config.get("emb_size", 128))
        num_attn_heads = int(model_config.get("num_attn_heads", 4))
        num_en = int(model_config.get("num_en", 2))
        model = SAKT(
            num_c=num_c,
            seq_len=seq_len,
            emb_size=emb_size,
            num_attn_heads=num_attn_heads,
            dropout=dropout,
            num_en=num_en,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "akt":
        d_model = int(model_config.get("d_model", model_config.get("emb_size", 128)))
        n_blocks = int(model_config.get("n_blocks", 1))
        d_ff = int(model_config.get("d_ff", 256))
        kq_same = int(model_config.get("kq_same", 1))
        final_fc_dim = int(model_config.get("final_fc_dim", 512))
        num_attn_heads = int(model_config.get("num_attn_heads", 4))
        separate_qa = bool(model_config.get("separate_qa", False))
        l2 = float(model_config.get("l2", 1e-5))
        use_pid = bool(model_config.get("use_pid", True))
        n_pid = num_q if (use_pid and num_q > 0) else 0
        model = AKT(
            n_question=num_c,
            n_pid=n_pid,
            d_model=d_model,
            n_blocks=n_blocks,
            dropout=dropout,
            d_ff=d_ff,
            kq_same=kq_same,
            final_fc_dim=final_fc_dim,
            num_attn_heads=num_attn_heads,
            separate_qa=separate_qa,
            l2=l2,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "simplekt":
        d_model = int(model_config.get("d_model", model_config.get("emb_size", 128)))
        n_blocks = int(model_config.get("n_blocks", 2))
        d_ff = int(model_config.get("d_ff", 256))
        kq_same = int(model_config.get("kq_same", 1))
        final_fc_dim = int(model_config.get("final_fc_dim", 256))
        final_fc_dim2 = int(model_config.get("final_fc_dim2", 128))
        num_attn_heads = int(model_config.get("num_attn_heads", 4))
        separate_qa = bool(model_config.get("separate_qa", False))
        l2 = float(model_config.get("l2", 1e-5))
        use_pid = bool(model_config.get("use_pid", True))
        n_pid = num_q if (use_pid and num_q > 0) else 0
        model = simpleKT(
            n_question=num_c,
            n_pid=n_pid,
            d_model=d_model,
            n_blocks=n_blocks,
            dropout=dropout,
            d_ff=d_ff,
            seq_len=seq_len,
            kq_same=kq_same,
            final_fc_dim=final_fc_dim,
            final_fc_dim2=final_fc_dim2,
            num_attn_heads=num_attn_heads,
            separate_qa=separate_qa,
            l2=l2,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "saint":
        emb_size = int(model_config.get("emb_size", model_config.get("d_model", 128)))
        num_attn_heads = int(model_config.get("num_attn_heads", 4))
        n_blocks = int(model_config.get("n_blocks", 2))
        model = SAINT(
            num_q=num_q,
            num_c=num_c,
            seq_len=seq_len,
            emb_size=emb_size,
            num_attn_heads=num_attn_heads,
            dropout=dropout,
            n_blocks=n_blocks,
            emb_type=emb_type,
            emb_path=emb_path,
        )
    elif key == "qikt":
        emb_size = int(model_config.get("emb_size", 128))
        mlp_layer_num = int(model_config.get("mlp_layer_num", 1))
        # QIKTNet unpacks the 5-tuple emitted by QueEmb under emb_type == "iekt"
        qikt_emb_type = "iekt" if emb_type in ("qid", "qaid", "") else emb_type
        other_config = dict(
            model_config.get(
                "other_config",
                {
                    "output_mode": "an",
                    "output_c_all_lambda": 1.0,
                    "output_c_next_lambda": 1.0,
                    "output_q_all_lambda": 1.0,
                    "output_q_next_lambda": 0.0,
                    "loss_c_all_lambda": 1.0,
                    "loss_c_next_lambda": 1.0,
                    "loss_q_all_lambda": 1.0,
                    "loss_q_next_lambda": 1.0,
                },
            )
        )
        model = QIKT(
            num_q=num_q,
            num_c=num_c,
            emb_size=emb_size,
            dropout=dropout,
            emb_type=qikt_emb_type,
            emb_path=emb_path,
            device=dev,
            mlp_layer_num=mlp_layer_num,
            other_config=other_config,
            max_concepts=max_concepts,
        )
    else:
        raise ValueError(
            f"Unsupported pyKT baseline model '{model_name}'. "
            f"Expected one of {list(SUPPORTED_PYKT_MODELS)}."
        )

    model = model.to(dev)
    if hasattr(model, "device"):
        model.device = dev
    if hasattr(model, "model"):
        if hasattr(model.model, "device"):
            model.model.device = dev
        if hasattr(model.model, "que_emb") and hasattr(model.model.que_emb, "device"):
            model.model.que_emb.device = dev

    # Apple Silicon MPS does not support float64 (.double()) called in QueBaseModel.get_loss
    if key == "qikt" and dev.type == "mps":
        def _mps_safe_get_loss(ys: torch.Tensor, rshft: torch.Tensor, sm: torch.Tensor) -> torch.Tensor:
            y_pred = torch.masked_select(ys, sm).float().clamp(1e-7, 1.0 - 1e-7)
            y_true = torch.masked_select(rshft, sm).float()
            return torch.nn.functional.binary_cross_entropy(y_pred, y_true)
        model.get_loss = _mps_safe_get_loss  # type: ignore[method-assign]

    return model
