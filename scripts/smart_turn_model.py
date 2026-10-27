"""Smart Turn v3.2 model definition shared by the conversion and benchmark scripts.

Mirrors `SmartTurnV3Model` from pipecat-ai/smart-turn train.py: the Whisper-tiny
encoder (max_source_positions=400, i.e. 8 s of 80-bin log-mel) plus attention
pooling and the classifier head. Weights come from the reference fp32 ONNX export
(`smart-turn-v3.2-gpu.onnx`), which is the source of truth.

Not a standalone script: imported by `smart_turn_convert.py` (sys.path insert).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D_MODEL = 384
N_HEADS = 6
N_LAYERS = 4
FFN = 1536
N_MELS = 80
N_FRAMES = 800
N_POSITIONS = 400


class EncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(D_MODEL)
        self.q_proj = nn.Linear(D_MODEL, D_MODEL)
        self.k_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.v_proj = nn.Linear(D_MODEL, D_MODEL)
        self.out_proj = nn.Linear(D_MODEL, D_MODEL)
        self.final_layer_norm = nn.LayerNorm(D_MODEL)
        self.fc1 = nn.Linear(D_MODEL, FFN)
        self.fc2 = nn.Linear(FFN, D_MODEL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        head_dim = D_MODEL // N_HEADS
        h = self.self_attn_layer_norm(x)
        q = (self.q_proj(h) * (head_dim ** -0.5)).view(b, t, N_HEADS, head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, N_HEADS, head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, N_HEADS, head_dim).transpose(1, 2)
        attn = torch.softmax(q @ k.transpose(-1, -2), dim=-1)
        o = (attn @ v).transpose(1, 2).reshape(b, t, D_MODEL)
        x = x + self.out_proj(o)
        h = self.final_layer_norm(x)
        return x + self.fc2(F.gelu(self.fc1(h)))


class SmartTurn(nn.Module):
    """(batch, 80, 800) log-mel -> (batch, 1) completion logit (no sigmoid)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(N_MELS, D_MODEL, 3, padding=1)
        self.conv2 = nn.Conv1d(D_MODEL, D_MODEL, 3, stride=2, padding=1)
        self.embed_positions = nn.Parameter(torch.zeros(N_POSITIONS, D_MODEL))
        self.layers = nn.ModuleList(EncoderLayer() for _ in range(N_LAYERS))
        self.layer_norm = nn.LayerNorm(D_MODEL)
        self.pool_0 = nn.Linear(D_MODEL, 256)
        self.pool_2 = nn.Linear(256, 1)
        self.cls_0 = nn.Linear(D_MODEL, 256)
        self.cls_1 = nn.LayerNorm(256)
        self.cls_4 = nn.Linear(256, 64)
        self.cls_6 = nn.Linear(64, 1)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(input_features))
        x = F.gelu(self.conv2(x))
        x = x.transpose(1, 2) + self.embed_positions
        for layer in self.layers:
            x = layer(x)
        x = self.layer_norm(x)
        weights = torch.softmax(self.pool_2(torch.tanh(self.pool_0(x))), dim=1)
        pooled = (x * weights).sum(dim=1)
        h = F.gelu(self.cls_1(self.cls_0(pooled)))
        h = F.gelu(self.cls_4(h))
        return self.cls_6(h)


def onnx_state_dict(onnx_path: str) -> dict[str, np.ndarray]:
    """Map ONNX initializers onto `SmartTurn` parameter names by tracing the graph.

    Named initializers map directly. The exporter stores Linear weights as
    anonymous transposed MatMul constants (`val_*`); each one is identified by the
    bias its MatMul output is added to (k_proj has no bias, so it is the remaining
    384x384 projection fed by the same layer norm as q/v).
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(onnx_path)
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    out: dict[str, np.ndarray] = {}
    direct = {
        "inner.encoder.conv1.weight": "conv1.weight",
        "inner.encoder.conv1.bias": "conv1.bias",
        "inner.encoder.conv2.weight": "conv2.weight",
        "inner.encoder.conv2.bias": "conv2.bias",
        "inner.encoder.embed_positions.weight": "embed_positions",
        "inner.encoder.layer_norm.weight": "layer_norm.weight",
        "inner.encoder.layer_norm.bias": "layer_norm.bias",
        "inner.pool_attention.0.bias": "pool_0.bias",
        "inner.pool_attention.2.bias": "pool_2.bias",
        "inner.classifier.0.bias": "cls_0.bias",
        "inner.classifier.1.weight": "cls_1.weight",
        "inner.classifier.1.bias": "cls_1.bias",
        "inner.classifier.4.bias": "cls_4.bias",
        "inner.classifier.6.bias": "cls_6.bias",
    }
    for i in range(N_LAYERS):
        p = f"inner.encoder.layers.{i}."
        for sub in ("self_attn_layer_norm", "final_layer_norm"):
            for kind in ("weight", "bias"):
                direct[f"{p}{sub}.{kind}"] = f"layers.{i}.{sub}.{kind}"
        for proj in ("q_proj", "v_proj", "out_proj"):
            direct[f"{p}self_attn.{proj}.bias"] = f"layers.{i}.{proj}.bias"
        for fc in ("fc1", "fc2"):
            direct[f"{p}{fc}.bias"] = f"layers.{i}.{fc}.bias"
    for src, dst in direct.items():
        out[dst] = inits[src]

    # Gemm nodes carry the classifier weights as named initializers (transB=1).
    for src, dst in (("inner.classifier.0.weight", "cls_0.weight"),
                     ("inner.classifier.4.weight", "cls_4.weight"),
                     ("inner.classifier.6.weight", "cls_6.weight")):
        gemm = consumers[src][0]
        assert gemm.op_type == "Gemm"
        trans_b = next((a.i for a in gemm.attribute if a.name == "transB"), 0)
        out[dst] = inits[src] if trans_b else inits[src].T

    bias_to_param = {src: dst for src, dst in direct.items() if src.endswith(".bias")}
    k_candidates: dict[str, list[str]] = {}
    q_inputs: dict[int, str] = {}
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in inits:
            continue
        weight_name = node.input[1]
        weight = inits[weight_name]
        bias_param = None
        for consumer in consumers.get(node.output[0], []):
            if consumer.op_type == "Add":
                for name in consumer.input:
                    if name in bias_to_param:
                        bias_param = bias_to_param[name]
        if bias_param is None:
            k_candidates.setdefault(node.input[0], []).append(weight_name)
            continue
        # MatMul stores (in, out); nn.Linear wants (out, in).
        out[bias_param.replace(".bias", ".weight")] = weight.T
        if bias_param.endswith("q_proj.bias"):
            q_inputs[int(bias_param.split(".")[1])] = node.input[0]

    # k_proj: the bias-less MatMul sharing its input (the layer norm) with q_proj.
    for i in range(N_LAYERS):
        (k_name,) = k_candidates[q_inputs[i]]
        out[f"layers.{i}.k_proj.weight"] = inits[k_name].T
    return out


def load_reference_model(onnx_path: str) -> SmartTurn:
    model = SmartTurn().eval()
    state = {k: torch.from_numpy(np.ascontiguousarray(v)).float() for k, v in onnx_state_dict(onnx_path).items()}
    model.load_state_dict(state, strict=True)
    return model


# --------------------------------------------------------------------------- ANE layout

def _conv1x1(linear: nn.Linear) -> nn.Conv2d:
    conv = nn.Conv2d(linear.in_features, linear.out_features, 1, bias=linear.bias is not None)
    conv.weight.data = linear.weight.data[:, :, None, None].clone()
    if linear.bias is not None:
        conv.bias.data = linear.bias.data.clone()
    return conv


class ChannelLayerNorm(nn.Module):
    """LayerNorm over C for (B, C, 1, S) tensors."""

    def __init__(self, norm: nn.LayerNorm) -> None:
        super().__init__()
        self.eps = norm.eps
        self.weight = nn.Parameter(norm.weight.data[None, :, None, None].clone())
        self.bias = nn.Parameter(norm.bias.data[None, :, None, None].clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        centered = x - mean
        var = (centered * centered).mean(dim=1, keepdim=True)
        return centered * torch.rsqrt(var + self.eps) * self.weight + self.bias


class ANEEncoderLayer(nn.Module):
    def __init__(self, layer: EncoderLayer) -> None:
        super().__init__()
        self.ln1 = ChannelLayerNorm(layer.self_attn_layer_norm)
        self.q = _conv1x1(layer.q_proj)
        self.k = _conv1x1(layer.k_proj)
        self.v = _conv1x1(layer.v_proj)
        self.out = _conv1x1(layer.out_proj)
        self.ln2 = ChannelLayerNorm(layer.final_layer_norm)
        self.fc1 = _conv1x1(layer.fc1)
        self.fc2 = _conv1x1(layer.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head_dim = D_MODEL // N_HEADS
        h = self.ln1(x)
        q = self.q(h) * (head_dim ** -0.5)
        k, v = self.k(h), self.v(h)
        heads = []
        for qi, ki, vi in zip(q.split(head_dim, dim=1), k.split(head_dim, dim=1), v.split(head_dim, dim=1)):
            weights = torch.softmax(torch.einsum("bchq,bchk->bkhq", qi, ki), dim=1)
            heads.append(torch.einsum("bkhq,bchk->bchq", weights, vi))
        x = x + self.out(torch.cat(heads, dim=1))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class SmartTurnANE(nn.Module):
    """Same function as `SmartTurn`, in Apple's ANE transformer layout.

    Activations stay (B, C, 1, S); linears are 1x1 convs; attention is per head
    with einsum (ml-ane-transformers). Input/output contract is unchanged:
    (1, 80, 800) log-mel -> (1, 1) logit.
    """

    def __init__(self, ref: SmartTurn) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(N_MELS, D_MODEL, (1, 3), padding=(0, 1))
        self.conv1.weight.data = ref.conv1.weight.data[:, :, None, :].clone()
        self.conv1.bias.data = ref.conv1.bias.data.clone()
        self.conv2 = nn.Conv2d(D_MODEL, D_MODEL, (1, 3), stride=(1, 2), padding=(0, 1))
        self.conv2.weight.data = ref.conv2.weight.data[:, :, None, :].clone()
        self.conv2.bias.data = ref.conv2.bias.data.clone()
        self.positions = nn.Parameter(ref.embed_positions.data.T[None, :, None, :].clone())
        self.layers = nn.ModuleList(ANEEncoderLayer(layer) for layer in ref.layers)
        self.ln = ChannelLayerNorm(ref.layer_norm)
        self.pool_0 = _conv1x1(ref.pool_0)
        self.pool_2 = _conv1x1(ref.pool_2)
        self.cls_0, self.cls_1, self.cls_4, self.cls_6 = ref.cls_0, ref.cls_1, ref.cls_4, ref.cls_6

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(input_features[:, :, None, :]))
        x = F.gelu(self.conv2(x)) + self.positions
        for layer in self.layers:
            x = layer(x)
        x = self.ln(x)
        weights = torch.softmax(self.pool_2(torch.tanh(self.pool_0(x))), dim=3)
        pooled = (x * weights).sum(dim=3)[:, :, 0]
        h = F.gelu(self.cls_1(self.cls_0(pooled)))
        h = F.gelu(self.cls_4(h))
        return self.cls_6(h)
