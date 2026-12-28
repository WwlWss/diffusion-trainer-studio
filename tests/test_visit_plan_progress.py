"""Update-boundary and checkpoint corruption controls."""
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest

from mikazuki.visit_plan import fingerprint
from mikazuki.visit_plan_runtime import VisitRuntime, STATE_FILE
from tests.test_visit_plan import config, make_plan
from tests.test_visit_plan_ddp import _Module


class AcceleratorStub:
    process_index = 0
    num_processes = 1
    sync_gradients = True
    optimizer_step_was_skipped = False
    _models = [object(), object()]
    _optimizers = [object()]
    _schedulers = [object()]
    scaler = object()
    files = ("random_states_0.pkl", "model.safetensors", "model_1.safetensors",
             "optimizer.bin", "scheduler.bin", "scaler.pt")

    def save_state(self, name):
        folder = Path(name)
        folder.mkdir()
        for item in self.files:
            (folder / item).write_bytes(b"demo")

    def wait_for_everyone(self):
        pass


class ProgressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = config(make_plan(self.root))
        self.acc = AcceleratorStub()

    def runtime(self, **options):
        run = VisitRuntime(SimpleNamespace(**(self.cfg | options)), "anima-finetune", dataset_module=_Module)
        self.addCleanup(run.plan.close)
        return run

    def advance(self, runtime):
        batch_no = runtime.schedule.ends[runtime.consumed_windows] - 1
        runtime._observed = batch_no + 1
        runtime.commit({"visit_batch":batch_no}, self.acc)

    @staticmethod
    def trace(runtime):
        data = runtime.dataset
        return [(data[i]["visit_ids"], data[i]["captions"], runtime.schedule.window(i))
                for i in range(runtime.next_batch, len(data))]

    def test_prefetch_skip_boundary_and_finish(self):
        run = self.runtime()
        original = self.trace(run)
        self.assertEqual(run.next_batch, 0)
        self.acc.optimizer_step_was_skipped = True
        for i in range(run.schedule.steps):
            self.advance(run)
            self.acc.optimizer_step_was_skipped = False
            checkpoint = self.root/f"window{i}"
            run.save_state(self.acc,checkpoint)
            restored = self.runtime(resume=checkpoint)
            self.assertEqual(restored.global_step,i)
            self.assertEqual(restored.next_batch,run.schedule.ends[i])
            self.assertEqual(original[restored.next_batch:],self.trace(restored))
            self.assertEqual(restored.progress(), run.progress())
        self.assertTrue(restored.finished)
        self.assertEqual(restored.progress()["remaining_visits"],0)

    def test_reject_wrong_progress_or_inputs(self):
        run = self.runtime()
        self.advance(run)
        checkpoint = self.root/"saved"
        run.save_state(self.acc,checkpoint)
        for opts in ({"seed":90},{"gradient_accumulation_steps":3},{"train_batch_size":1},
                     {"train_qwen3_text_encoder":True}, {"max_train_steps":1}, {"resolution":"96,96"}):
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError,"schedule changed"):
                self.runtime(resume=checkpoint,**opts)
        state = checkpoint/STATE_FILE
        text = state.read_text(encoding="utf-8")
        state.write_text(json.dumps(json.loads(text) | {"global_step":0}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"checksum"):
            self.runtime(resume=checkpoint)
        state.write_text(text, encoding="utf-8")
        (checkpoint/"optimizer.bin").write_bytes(b"edit")
        with self.assertRaisesRegex(ValueError,"incomplete"):
            self.runtime(resume=checkpoint)
        (checkpoint/"optimizer.bin").unlink()
        with self.assertRaisesRegex(ValueError,"incomplete"):
            self.runtime(resume=checkpoint)
        state.unlink()
        with self.assertRaisesRegex(ValueError,"missing"):
            self.runtime(resume=checkpoint)

    def test_reject_changed_record_after_index(self):
        run = self.runtime()
        self.assertEqual(run.plan[0].caption,"demo, 1 / 0")
        with run.plan.path.open("r+b") as f:
            raw = f.readline()
            f.seek(0)
            f.write(raw.replace(b"demo",b"junk"))
        with self.assertRaisesRegex(ValueError,"record changed"):
            run.plan[0]

    def test_partial_state_never_published(self):
        run = self.runtime()
        path = self.root/"unsafe"
        run._observed = 1
        with self.assertRaisesRegex(ValueError,"boundary"):
            run.save_state(self.acc,path)
        run._observed = 0
        self.acc.save_state = lambda name: Path(name).mkdir()
        with self.assertRaisesRegex(ValueError,"RNG"):
            run.save_state(self.acc,path)
        self.assertFalse(path.exists())

    def test_incomplete_accelerate_save_is_rejected_before_publication(self):
        run = self.runtime()
        self.advance(run)
        save = self.acc.save_state
        for omitted in self.acc.files:
            with self.subTest(omitted=omitted):
                def partial_save(name):
                    save(name)
                    (Path(name) / omitted).unlink()

                self.acc.save_state = partial_save
                checkpoint = self.root / ("incomplete-" + omitted)
                with self.assertRaisesRegex(ValueError, omitted):
                    run.save_state(self.acc, checkpoint)
                self.assertFalse(checkpoint.exists())

    def test_zero_length_state_is_not_published(self):
        run = self.runtime()
        save = self.acc.save_state

        def truncated_save(name):
            save(name)
            (Path(name) / "scheduler.bin").write_bytes(b"")

        self.acc.save_state = truncated_save
        checkpoint = self.root / "truncated"
        with self.assertRaisesRegex(ValueError, "scheduler.bin"):
            run.save_state(self.acc, checkpoint)
        self.assertFalse(checkpoint.exists())

    def test_finished_resume_rejects_incomplete_legacy_inventory(self):
        run = self.runtime()
        while not run.finished:
            self.advance(run)
        for omitted in ("model.safetensors", "optimizer.bin"):
            with self.subTest(omitted=omitted):
                checkpoint = self.root / ("legacy-" + omitted)
                run.save_state(self.acc, checkpoint)
                # Older writers could sign an inventory that was missing a file
                # from the outset. A finished resume never calls load_state.
                (checkpoint / omitted).unlink()
                path = checkpoint / STATE_FILE
                state = json.loads(path.read_text(encoding="utf-8"))
                state.pop("progress_sha256")
                state["state_files"].pop(omitted)
                state["progress_sha256"] = fingerprint(state)
                path.write_text(json.dumps(state), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, omitted):
                    self.runtime(resume=checkpoint)
