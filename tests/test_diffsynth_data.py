import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mikazuki.diffsynth_data import collect_samples, resolve_models, write_metadata


class DiffSynthDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "图片 数据集"
        self.data.mkdir()
        self.models = self.root / "models"
        self.models.mkdir()
        for filename in ("dit.safetensors", "encoder.safetensors", "vae.safetensors", "tokenizer.json"):
            (self.models / filename).touch()
        self.config = {
            "pretrained_model_name_or_path": str(self.models / "dit.safetensors"),
            "text_encoder": str(self.models / "encoder.safetensors"),
            "vae": str(self.models / "vae.safetensors"),
            "tokenizer_path": str(self.models),
        }

    def image(self, filename, prompt):
        path = self.data / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        if prompt is not None:
            path.with_suffix(".txt").write_text(prompt, encoding="utf-8-sig")
        return path

    def test_weights_follow_diffsynth_order_and_require_local_tokenizer(self):
        expected = [str(self.models / f"{stem}.safetensors") for stem in ("dit", "encoder", "vae")]
        self.assertEqual(resolve_models(self.config), expected)
        (self.models / "tokenizer.json").unlink()
        with self.assertRaisesRegex(ValueError, "tokenizer.json"):
            resolve_models(self.config)

    def test_shards_expand_in_number_order_from_folder_or_individual_file(self):
        folder = self.models / "文本编码器"
        folder.mkdir()
        shards = [folder / f"model-{n:05d}-of-00002.safetensors" for n in (1, 2)]
        for shard in reversed(shards):
            shard.touch()
        (folder / "model.safetensors.index.json").touch()
        for value in (folder, *shards):
            with self.subTest(value=value):
                paths = resolve_models(dict(self.config, text_encoder=str(value)))
                self.assertEqual(paths[1], [str(p) for p in shards])
        (folder / "unrelated.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "多套"):
            resolve_models(dict(self.config, text_encoder=str(folder)))
        paths = resolve_models(dict(self.config, pretrained_model_name_or_path=str(shards[0])))
        self.assertEqual(paths[0], [str(p) for p in shards])
        shards[1].unlink()
        with self.assertRaisesRegex(ValueError, "分片不完整"):
            resolve_models(dict(self.config, text_encoder=str(shards[0])))

    def test_invalid_model_inputs_fail_before_launch(self):
        bad = self.models / "model.ckpt"
        bad.touch()
        for key in self.config:
            for value in (None, "", self.models / "missing", bad, "https://example.com/m", r"\\host\share\m"):
                with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                    resolve_models({**self.config, key: value})
        with self.assertRaisesRegex(ValueError, "VAE"):
            resolve_models(dict(self.config, vae=str(self.models)))

    def test_recursive_images_keep_relative_paths_and_only_top_level_repeats(self):
        self.image("根.PNG", "  第一行\n第二行  ")
        self.image("2_风景/5_雪/景.webp", "冬季")
        self.image("普通/夜.jpeg", "夜景")
        self.image("unused.dat", None)
        before = sorted(self.data.rglob("*"))
        self.assertEqual(collect_samples(str(self.data)), [
            ("根.PNG", "第一行\n第二行"),
            ("2_风景/5_雪/景.webp", "冬季"),
            ("2_风景/5_雪/景.webp", "冬季"),
            ("普通/夜.jpeg", "夜景"),
        ])
        self.assertEqual(sorted(self.data.rglob("*")), before)

    def test_invalid_captions_are_reported_without_silent_skips(self):
        with self.assertRaisesRegex(ValueError, "图片"):
            collect_samples(str(self.data))
        self.image("a.jpg", "ok")
        caption = self.image("b.bmp", None).with_suffix(".txt")
        with self.assertRaisesRegex(ValueError, r"b\.txt"):
            collect_samples(str(self.data))
        caption.write_text(" \n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "为空"):
            collect_samples(str(self.data))
        caption.write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            collect_samples(str(self.data))

    def test_repeats_are_checked_before_expansion(self):
        for repeat in ("0", "999999999999999999999"):
            with self.subTest(repeat=repeat):
                image = self.image(f"{repeat}_folder/p.png", "prompt")
                with self.assertRaisesRegex(ValueError, "重复次数"):
                    collect_samples(str(self.data))
                image.unlink()

    def test_rejects_caption_symlinks_outside_dataset(self):
        caption = self.image("a.png", None).with_suffix(".txt")
        other = self.root / "private.txt"
        other.write_text("secret", encoding="utf-8")
        try:
            caption.symlink_to(other)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows can require elevated privileges to create symlinks.
            caption.touch()
            resolve = Path.resolve
            redirect = patch.object(Path, "resolve", lambda p: other if p == caption else resolve(p))
            redirect.start()
            self.addCleanup(redirect.stop)
        with self.assertRaisesRegex(ValueError, "标注"):
            collect_samples(str(self.data))

    def test_jsonl_preserves_prompts_even_with_a_legacy_system_encoding(self):
        samples = [
            ("训练/图像1.jpg", "NA"),
            ("训练/图像2.png", "123"),
            ("训练/图像3.bmp", '中文、逗号，"引号"\n下一行 😀'),
        ]
        path = self.root / "训练.jsonl"
        write_metadata(path, samples)
        lines = path.read_text(encoding="ascii").splitlines()
        self.assertEqual([json.loads(line.strip()) for line in lines],
                         [{"image": image, "prompt": prompt} for image, prompt in samples])
        original = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "无法创建"):
            write_metadata(path, [("x.png", "replacement")])
        self.assertEqual(path.read_bytes(), original)

    def test_invalid_metadata_never_written(self):
        path = self.root / "train.jsonl"
        for image in ("../escape.png", "C:/absolute.png", r"..\escape.png", "/absolute", "https://example.com/x.png"):
            with self.subTest(image=image), self.assertRaises(ValueError):
                write_metadata(path, [(image, "prompt")])
            self.assertFalse(path.exists())
        with self.assertRaisesRegex(ValueError, "jsonl"):
            write_metadata(self.root / "train.csv", [("x.png", "caption")])
        for malformed in (None, [], [None], [("x.png",)], [("x.png", None)], [("x.png", " ")]):
            with self.subTest(samples=malformed), self.assertRaises(ValueError):
                write_metadata(path, malformed)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
