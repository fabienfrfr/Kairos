"""One-image-row memorization probes for the single-scale anomaly of the stride sweep.

Usage (from the repo root, resumable: rerun the same command):
  LR=0.001 python scripts/experiments/diagnostics/diagnose_single_scale.py NAME --stride 1 [--control] [--p-max 0.3]
`--control` swaps the network for a plain transformer; data, masking, loss, optimizer and CE stay the harness's.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import torch
import yaml
from torch import nn

ROOT = Path(__file__).parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "experiments")]

import learning_curves as lc
import run_stride_sweep as sweep
from exploration.plan import apply_overrides

import kairos.modeling as km


def use_plain_transformer(positions: bool = True) -> None:
    init = km.KairosDiffusionFM.__init__

    def new_init(self, config, *args, **kwargs):
        init(self, config, *args, **kwargs)
        d = config.hidden_size
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.ctrl = nn.ModuleDict(
            {
                "tok": nn.Embedding(config.vocab_size, d),
                "pos": nn.Embedding(2048, d),
                "body": nn.TransformerEncoder(layer, 4, enable_nested_tensor=False),
                "norm": nn.LayerNorm(d),
                "head": nn.Linear(d, config.vocab_size),
                "octet": nn.Linear(d, config.num_octet_families),
            }
        )

    def forward(self, input_ids=None, decoder_input_ids=None, logits_mask=None, **kwargs):
        x = decoder_input_ids if decoder_input_ids is not None else input_ids
        c = self.ctrl
        h = c["tok"](x)
        if positions:
            h = h + c["pos"](torch.arange(x.shape[1], device=x.device))
        h = c["norm"](c["body"](h))
        h = h[logits_mask] if logits_mask is not None else h
        return km.KairosOutput(logits=c["head"](h), octet_logits=c["octet"](h))

    km.KairosDiffusionFM.__init__ = new_init
    km.KairosDiffusionFM.forward = forward


def bypass_codec() -> None:
    """Hands the embeddings straight to the backbone and its output to the head (only meaningful at stride 1)."""
    km.PyramidalCodec.encode = lambda self, h: km.CodecOutput(scales=[h], length=h.shape[1])
    km.PyramidalCodec.decode = lambda self, out: out.scales[0]


def unit_embeddings() -> None:
    """Rescales the embedding output to unit RMS (it starts tiny with the 0.02 initialization)."""
    orig = km.KairosEmbedding.forward

    def forward(self, *args, **kwargs):
        h = orig(self, *args, **kwargs)
        return h / h.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()

    km.KairosEmbedding.forward = forward


def plain_residual() -> None:
    """Each layer takes the previous layer's output, instead of AttnRes's mix of earlier outputs."""
    init = km.KairosBackbone.__init__

    def new_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.attnres_block_size = 1

    km.KairosBackbone.__init__ = new_init
    km.KairosAttnRes.forward = lambda self, prior_values: prior_values[-1]


def linear_head() -> None:
    """Separate linear output layer in place of the head tied to the token embedding."""
    init = km.KairosDiffusionFM.__init__
    orig = km.KairosDiffusionFM.forward

    def new_init(self, config, *args, **kwargs):
        init(self, config, *args, **kwargs)
        self.free_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, *args, **kwargs):
        captured = []
        hook = self.norm.register_forward_hook(lambda mod, inputs, out: captured.append(out))
        result = orig(self, *args, **kwargs)
        hook.remove()
        h, mask = captured[-1], kwargs.get("logits_mask")
        result.logits = self.free_head(h[mask] if mask is not None else h)
        return result

    km.KairosDiffusionFM.__init__ = new_init
    km.KairosDiffusionFM.forward = forward


def learned_position() -> None:
    """Gives Kairos the control's learned absolute position: unit-RMS embeddings plus an N(0, 1) position table."""
    init = km.KairosDiffusionFM.__init__
    orig = km.KairosEmbedding.forward

    def new_init(self, config, *args, **kwargs):
        init(self, config, *args, **kwargs)
        self.embedding.abs_pos = nn.Embedding(2048, config.hidden_size)

    def forward(self, *args, **kwargs):
        h = orig(self, *args, **kwargs)
        h = h / h.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
        return h + self.abs_pos(torch.arange(h.shape[-2], device=h.device)).to(h.dtype)

    km.KairosDiffusionFM.__init__ = new_init
    km.KairosEmbedding.forward = forward


def residual_mixers() -> None:
    """Candidate fix: every rank-r codec mixer adds to its input instead of replacing it."""
    make = km.PyramidalCodec._make_bottleneck_mixer

    class Residual(nn.Sequential):
        def forward(self, x):
            return x + super().forward(x)

    km.PyramidalCodec._make_bottleneck_mixer = lambda self, d: Residual(*make(self, d))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--p-max", type=float, default=None, help="training mask rate upper bound")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--budget-s", type=float, default=200)
    parser.add_argument("--no-pos", action="store_true", help="control without its position embedding")
    parser.add_argument("--no-codec", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="model overrides, e.g. attn_type='\"vanilla\"'")
    patches = {"unit-embed": unit_embeddings, "plain-residual": plain_residual, "linear-head": linear_head, "learned-pos": learned_position, "residual-mixers": residual_mixers}
    parser.add_argument("--patch", nargs="*", default=[], choices=patches)
    args = parser.parse_args()
    for name in args.patch:
        patches[name]()
    if args.no_codec:
        bypass_codec()
    if args.control:
        use_plain_transformer(positions=not args.no_pos)
    work = Path("/tmp/diag") / args.name
    work.mkdir(parents=True, exist_ok=True)
    config = apply_overrides(yaml.safe_load(sweep.BASE.read_text()), sweep.stride_overrides(args.stride))
    config["model"].update({k: json.loads(v) for k, v in (item.split("=", 1) for item in args.set)})
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    row = sweep.load_rows("image_caption")[0][:1]
    (work / "rows.pkl").write_bytes(pickle.dumps((row, row)))
    out = sweep.RESULTS / "diagnostic" / f"{args.name}.json"
    extra = {} if args.p_max is None else {"mask_p_max": args.p_max}
    run = lc.run(
        argparse.Namespace(
            command="run", source="hf", spec=None, config=str(work / "config.yaml"), rows=1, steps=args.steps,
            batch_size=1, lr=float(os.environ.get("LR", "0.001")), seed=0, eval_every=30, eval_batches=16,
            ckpt_every=50, progress=False, budget_s=args.budget_s, stop_after=None, work=str(work), out=str(out),
            data=None, modality="image_caption", scale_factors=json.dumps({"image_caption": 4}), **extra,
        )
    )  # fmt: skip
    out.write_text(json.dumps(run, indent=1))
    ce = [r["ce"]["train"]["by_modality"] for r in run["log"]]
    print("RES", args.name, run["step"], "IMAGE", [round(c["IMAGE"], 2) for c in ce], "TEXT", round(ce[-1]["TEXT"], 2))


if __name__ == "__main__":
    main()
