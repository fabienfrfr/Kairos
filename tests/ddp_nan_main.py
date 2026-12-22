"""torchrun entrypoint: a NaN on one rank must never leave ranks disagreeing; run_dir is argv[1]."""

import faulthandler
import sys
from pathlib import Path

faulthandler.enable()  # Python traceback when the process segfaults inside C++

import torch
import torch.distributed as dist

from kairos.modeling import KairosConfig
from kairos.pipeline import DataConfig, KairosMultimodalPipeline, TrainConfig
from kairos.stability import optimizer_step, step_consensus

run_dir = Path(sys.argv[1])
texts = [{"modality": "text", "text": f"sentence {i} padded to a few dozen tokens."} for i in range(8)]
dc = DataConfig(text_examples=texts, max_len=64, batch_size=2, num_workers=0)
edc = DataConfig(text_examples=texts[:4], max_len=64, batch_size=2, num_workers=0)
tc = TrainConfig(epochs=1, mae_epochs=0, transition_epochs=0, run_dir=str(run_dir), eval_batches=2)
cfg = KairosConfig(d_model=16, n_heads=2, n_layers=1, num_modalities=8, attnres_block_size=2, use_memory_gate=True)

pipe = KairosMultimodalPipeline(cfg, dc, tc, eval_data_config=edc)
pipe.build()
assert pipe.distributed and pipe.world_size == 2, "expected a 2-rank DDP job"

# phase A: an unsynced parameter whose local optimizer decision differs per rank;
# only step_consensus can hand every rank the same verdict
extra = torch.nn.Parameter(torch.zeros(4))
opt_extra = torch.optim.SGD([extra], lr=0.1)
sch_extra = torch.optim.lr_scheduler.ConstantLR(opt_extra, factor=1.0, total_iters=2)
loss_a = extra.sum() * (float("nan") if pipe.rank == 1 else 1.0)
local_step = optimizer_step(
    loss_a, scaler=pipe.scaler, optimizer=opt_extra, scheduler=sch_extra, parameters=[extra], grad_clip=1.0
)
agreed_step = step_consensus(local_step, extra.device)
print(f"RESULT rank={pipe.rank} local_step={local_step} consensus_step={agreed_step}", flush=True)

# phase B: every batch is poisoned on rank 1 only; the run must skip everywhere and stay in sync
original_loss = pipe.hf_trainer.compute_loss


def one_rank_nan(model, inputs, **kwargs):
    out = original_loss(model, inputs, **kwargs)
    return out * (float("nan") if pipe.rank == 1 else 1.0)


pipe.hf_trainer.compute_loss = one_rank_nan
rows = pipe.train()
assert pipe.skipped_nonfinite_steps > 0, "a rank-1 NaN loss skipped nothing"
assert len(pipe.nan_log) == pipe.skipped_nonfinite_steps

finger = torch.cat([p.detach().reshape(-1)[:1] for p in pipe.model.parameters()])
gathered = [torch.empty_like(finger) for _ in range(pipe.world_size)]
dist.all_gather(gathered, finger)
synced = all(torch.equal(gathered[0], g) for g in gathered[1:])
assert synced, "model weights diverged across ranks after a one-rank NaN"
assert pipe.global_step == 0, f"the run still stepped despite skipping: {pipe.global_step}"

dist.destroy_process_group()
print(f"RESULT rank={pipe.rank} fingerprint_synced={synced} skipped={pipe.skipped_nonfinite_steps}", flush=True)