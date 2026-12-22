import json
import math

import pytest

import kairos.metrics as km
from kairos.pipeline import DataConfig, KairosMultimodalPipeline, TrainConfig


def test_the_log_appends_and_a_truncated_last_line_is_ignored(tmp_path):
    path = tmp_path / "metrics.jsonl"
    log = km.MetricsLog(path)
    log.event("start", step=0)
    log.step(1, 1, 5.0, 1e-3, 100)
    log.step(2, 1, 4.0, 1e-3, 200)
    log.close()
    with path.open("a") as fh:
        fh.write('{"event": "step", "step": 3, "lo')  # a crash while writing
    records = km.read_metrics(path)
    assert [r["event"] for r in records] == ["start", "step", "step"]


def test_a_step_recomputed_after_a_resume_keeps_its_last_record(tmp_path):
    log = km.MetricsLog(tmp_path / "m.jsonl")
    for step, loss in [(1, 5.0), (2, 4.0), (3, 9.0), (2, 4.1), (3, 3.9)]:  # steps 2 and 3 run again after the crash
        log.step(step, 1, loss, 1e-3, step * 10)
    log.close()
    rows = km.last_record_per_step(km.read_metrics(tmp_path / "m.jsonl"))
    assert [(r["step"], r["loss"]) for r in rows] == [(1, 5.0), (2, 4.1), (3, 3.9)]


def test_unigram_floor_is_the_smoothed_log_loss_of_the_training_frequencies():
    train, test = [0, 0, 0, 1], [0, 1]
    probs = [(3 + 1) / (4 + 3), (1 + 1) / (4 + 3)]  # vocabulary of 3 with add-one smoothing
    expected = -(math.log(probs[0]) + math.log(probs[1])) / 2
    assert km.unigram_floor(train, test, 3) == pytest.approx(expected)
    assert math.isnan(km.unigram_floor(train, [], 3))


def _pipe(run_dir, tiny_model, tiny_texts, tiny_rows, **train):
    data = DataConfig(text_examples=tiny_texts, multimodal_examples=tiny_rows, max_len=256, batch_size=2, num_workers=0)
    held = DataConfig(
        text_examples=tiny_texts[:4], multimodal_examples=tiny_rows[:2], max_len=256, batch_size=2, num_workers=0
    )
    config = TrainConfig(
        mae_epochs=1, transition_epochs=0, diffusion_epochs=1, save_every=10_000, last_ckpt_every=1, eval_every=3,
        run_dir=str(run_dir), plain_ce_batches=1, floor_windows=50, **train,
    )  # fmt: skip
    pipe = KairosMultimodalPipeline(tiny_model, data, config, eval_data_config=held)
    pipe.build()
    return pipe


def test_a_run_logs_every_step_the_plain_ce_by_modality_and_the_floors(tmp_path, tiny_model, tiny_texts, tiny_rows):
    pipe = _pipe(tmp_path, tiny_model, tiny_texts, tiny_rows)
    pipe.train(resume=False)
    records = km.read_metrics(tmp_path / "metrics.jsonl")
    kinds = [r["event"] for r in records]
    assert kinds[0] == "start" and kinds[-1] == "end" and kinds.count("step") == pipe.global_step
    start = records[0]
    assert start["resumed"] is False and start["unigram_floors"] and start["steps_per_epoch"] == len(pipe.loader)
    assert {"TEXT", "IMAGE"} <= set(start["unigram_floors"])
    evals = [r for r in records if r["event"] == "eval"]
    assert evals and evals[0]["step"] == 0 and len(evals) >= 2
    ce = evals[-1]["plain_ce"]
    assert (
        set(ce) == {"train", "heldout"} and "TEXT" in ce["train"]["by_modality"] and math.isfinite(ce["heldout"]["all"])
    )
    assert records[-2]["event"] == "step" or records[-2]["event"] == "eval"
    tokens = [r["tokens"] for r in records if r["event"] == "step"]
    assert tokens == sorted(tokens) and tokens[0] > 0


def test_measuring_the_plain_ce_does_not_change_the_training_random_stream(tmp_path, tiny_model, tiny_texts, tiny_rows):
    import torch

    pipe = _pipe(tmp_path, tiny_model, tiny_texts, tiny_rows)
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    km.plain_ce_by_modality(pipe, pipe.eval_loader, 1)
    assert torch.equal(torch.rand(3), expected)


def test_a_resumed_launch_appends_a_start_record_without_recomputing_the_floors(
    tmp_path, tiny_model, tiny_texts, tiny_rows
):
    class Crash(Exception):
        pass

    def crash(step, total, loss):
        if step == 3:
            raise Crash

    first = _pipe(tmp_path, tiny_model, tiny_texts, tiny_rows)
    with pytest.raises(Crash):
        first.train(resume=False, progress_callback=crash)
    second = _pipe(tmp_path, tiny_model, tiny_texts, tiny_rows)
    second.train(resume=True)
    starts = [r for r in km.read_metrics(tmp_path / "metrics.jsonl") if r["event"] == "start"]
    assert [s["resumed"] for s in starts] == [False, True] and "unigram_floors" not in starts[1]
    assert starts[1]["step"] == 2  # last.pt was written after step 2
    steps = [r["step"] for r in km.last_record_per_step(km.read_metrics(tmp_path / "metrics.jsonl"))]
    assert steps == list(range(1, second.global_step + 1))
    json.dumps(starts[0])  # plain JSON all the way
