"""A run killed at any step and restarted continues exactly where it stopped: same batches, same masks, same losses."""

import pytest
import torch

from kairos.pipeline import DataConfig, KairosMultimodalPipeline, TrainConfig, _SeededSampler


def _pipeline(tmp_path, tiny_model, tiny_texts, tiny_rows):
    data_config = DataConfig(
        text_examples=tiny_texts, multimodal_examples=tiny_rows, max_len=256, batch_size=2, num_workers=0
    )
    train_config = TrainConfig(
        mae_epochs=1,
        transition_epochs=0,
        diffusion_epochs=1,
        save_every=10_000,
        last_ckpt_every=1,
        eval_every=0,
        eval_every_epochs=None,
        run_dir=str(tmp_path),
    )
    torch.manual_seed(0)  # same initial weights for every pipeline of a test
    pipe = KairosMultimodalPipeline(tiny_model, data_config, train_config)
    pipe.build()
    return pipe


def test_the_order_of_an_epoch_depends_on_the_seed_and_the_epoch_only():
    first, again, other = _SeededSampler(50, seed=1), _SeededSampler(50, seed=1), _SeededSampler(50, seed=2)
    assert list(first) == list(again) != list(other)
    first.set_epoch(1)
    assert list(first) != list(again)
    again.set_epoch(1)
    assert list(first) == list(again) and sorted(first) == list(range(50))


def _train(pipe, resume, callback):
    torch.manual_seed(1)  # same masks for the runs that are compared; a resumed run restores them from its checkpoint
    return pipe.train(resume=resume, progress_callback=callback)


class _Crash(Exception):
    pass


@pytest.mark.parametrize("crash_at", [2, "epoch_end"])
def test_a_crashed_run_resumes_with_the_same_losses_as_an_uninterrupted_run(
    tmp_path, tiny_model, tiny_texts, tiny_rows, crash_at
):
    reference = _pipeline(tmp_path / "ref", tiny_model, tiny_texts, tiny_rows)
    losses = []
    _train(reference, False, lambda step, total, loss: losses.append((step, loss)))
    per_epoch = len(reference.loader)
    assert len(losses) == 2 * per_epoch and per_epoch >= 3
    stop = per_epoch if crash_at == "epoch_end" else crash_at

    crashed = _pipeline(tmp_path / "run", tiny_model, tiny_texts, tiny_rows)
    seen = []

    def crash(step, total, loss):
        seen.append((step, loss))
        if step == stop + 1:  # dies after step `stop` was checkpointed
            raise _Crash

    with pytest.raises(_Crash):
        _train(crashed, False, crash)
    assert (tmp_path / "run" / "checkpoints" / "last.pt").exists()

    resumed = _pipeline(tmp_path / "run", tiny_model, tiny_texts, tiny_rows)
    after = []
    _train(resumed, True, lambda step, total, loss: after.append((step, loss)))
    assert [s for s, _ in after] == [
        s for s, _ in losses[stop:]
    ]  # continues at the next step, ends at the planned total
    for (_, got), (_, want) in zip(after, losses[stop:], strict=True):
        assert got == pytest.approx(want, rel=1e-4)
    assert resumed.global_step == reference.global_step == 2 * per_epoch


def test_a_checkpoint_stores_the_position_in_the_epoch_and_the_random_state(
    tmp_path, tiny_model, tiny_texts, tiny_rows
):
    pipe = _pipeline(tmp_path, tiny_model, tiny_texts, tiny_rows)
    pipe._cursor = (3, 1.5)
    path = tmp_path / "c.pt"
    pipe._save(path, 0.5, epoch=2)
    ckpt = torch.load(path, map_location="cpu")  # weights_only: the state must hold plain types and tensors only
    assert (ckpt["epoch"], ckpt["epoch_batch"], ckpt["epoch_loss"]) == (2, 3, 1.5)
    assert {"torch", "python", "numpy"} <= set(ckpt["rng"])


def test_max_steps_stops_a_run_resumably_and_the_next_launch_finishes_it(tmp_path, tiny_model, tiny_texts, tiny_rows):
    reference = _pipeline(tmp_path / "ref", tiny_model, tiny_texts, tiny_rows)
    losses = []
    _train(reference, False, lambda step, total, loss: losses.append((step, loss)))

    first = _pipeline(tmp_path / "run", tiny_model, tiny_texts, tiny_rows)
    first.train_config.max_steps = 3
    _train(first, False, None)
    assert first.global_step == 3 and (tmp_path / "run" / "checkpoints" / "last.pt").exists()

    second = _pipeline(tmp_path / "run", tiny_model, tiny_texts, tiny_rows)
    after = []
    _train(second, True, lambda step, total, loss: after.append((step, loss)))
    assert [s for s, _ in after] == [s for s, _ in losses[3:]]
    for (_, got), (_, want) in zip(after, losses[3:], strict=True):
        assert got == pytest.approx(want, rel=1e-4)
    assert (tmp_path / "run" / "checkpoints" / "last.pt").exists()  # last.pt is never unlinked: a clean finish leaves the final state behind too


def test_two_pipelines_built_with_the_same_seed_start_from_the_same_weights(
    tmp_path, tiny_model, tiny_texts, tiny_rows
):
    def weights(path, seed):
        pipe = _pipeline(path, tiny_model, tiny_texts, tiny_rows)
        pipe.train_config.seed = seed
        pipe.build()
        return pipe.model.state_dict()

    a, b, c = weights(tmp_path / "a", 0), weights(tmp_path / "b", 0), weights(tmp_path / "c", 1)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a)
