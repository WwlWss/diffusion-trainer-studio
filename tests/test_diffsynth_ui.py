"""Exercise the four standard forms using the pinned frontend's real Schemastery."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest

from mikazuki.diffsynth_standard import TRAIN_TYPES, standard_config
from mikazuki.frontend_branding import APP_ASSET, home_html, patch_branding_index_html
from mikazuki.training_pages import DIFFSYNTH_PAGES, virtual_page_paths
from mikazuki.training_schema_factory import diffsynth_schema
from mikazuki.training_schema_overrides import override_raw_schema


ROOT = Path(__file__).resolve().parents[1]


class DiffSynthForms(unittest.TestCase):
    def test_fresh_root_preserves_branded_fallback_and_legacy_shell(self):
        source = (ROOT / "frontend/dist/index.html").read_text(encoding="utf-8")
        default = patch_branding_index_html(source)
        fresh = patch_branding_index_html(source, fresh_root=True)
        self.assertNotIn('<div id="app"></div>', default)
        self.assertEqual(fresh.count('<div id="app">'), 1)
        self.assertIn('<div id="app"></div><noscript>', fresh)
        self.assertIn(home_html(), fresh.split("<noscript>")[1].split("</noscript>")[0])
        self.assertIn(f'</noscript><script type="module" src="/assets/{APP_ASSET}"', fresh)
        with self.assertRaisesRegex(RuntimeError, "training fallback"):
            patch_branding_index_html(source.replace(APP_ASSET, "other.js"), fresh_root=True)

    def test_fixed_routes_only(self):
        names = {page.train_type for page in DIFFSYNTH_PAGES}
        self.assertEqual(names, set(TRAIN_TYPES))
        self.assertEqual(names, {"moss-image-lora", "moss-image-finetune", "krea2-lora", "krea2-finetune"})
        for page in DIFFSYNTH_PAGES:
            with self.subTest(page=page.path):
                self.assertTrue({page.path, *page.aliases} <= virtual_page_paths())
                self.assertIn("实验", page.description)
                self.assertIn("DiffSynth-Studio", page.description)
                self.assertIn("DiT", page.description)
        for name in ("sd3-lora", "moss-image-component", "krea2-turbo-lora"):
            with self.assertRaises(ValueError):
                diffsynth_schema(name)

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_real_schemas_keep_training_fields_and_defaults_separate(self):
        # Execute just the standalone Schemastery module and its helpers.
        # Loading the Vue app itself would require a browser and an API server.
        app = (ROOT / "frontend/dist/assets/app.547295de.js").read_text(encoding="utf-8")
        core = app[app.index("y4=Object.defineProperty,pt="):app.index(",B4=Object.defineProperty,Et=")]
        script = "var " + core + ";const Schema=Rs;\n"
        script += """
function inspect(schema) {
    const fields = Object.assign({}, ...schema.list.map(group => group.dict));
    const paths = Object.keys(fields).filter(key => fields[key].meta.role === "filepicker");
    const defaults = schema({});
    const edited = schema({learning_rate: 5e-7, gradient_checkpointing: false, resolution: 800});
    const invalid = [{resolution: 513}, {max_train_epochs: 0}, {learning_rate: 0}];
    if (fields.network_dim) invalid.push({network_dim: 513});
    for (const config of invalid) {
        try { schema(config) } catch { continue }
        throw new Error("Accepted invalid form " + JSON.stringify(config));
    }
    console.log(JSON.stringify({paths, keys: Object.keys(fields), defaults, edited}));
}
"""
        for page in DIFFSYNTH_PAGES:
            source = override_raw_schema(page.train_type, diffsynth_schema(page.train_type))
            script += f"inspect({source});\n"
        result = subprocess.run(
            ["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-1200:])
        paths = {"pretrained_model_name_or_path", "text_encoder", "vae", "tokenizer_path",
                 "train_data_dir", "output_dir"}
        for page, line in zip(DIFFSYNTH_PAGES, result.stdout.splitlines(), strict=True):
            with self.subTest(page=page.train_type):
                parsed = json.loads(line)
                defaults = dict(
                    output_name=page.train_type, output_dir="./output", resolution=512,
                    max_train_epochs=1, gradient_accumulation_steps=1, gradient_checkpointing=True,
                    learning_rate=1e-5, text_encoder_cpu=page.train_type == "moss-image-lora",
                )
                if page.train_type.endswith("-lora"):
                    defaults.update(network_dim=32, learning_rate=1e-4)
                self.assertEqual(set(parsed["paths"]), paths)
                self.assertEqual(set(parsed["keys"]), paths | defaults.keys())
                self.assertEqual(parsed["defaults"], defaults)
                self.assertEqual(standard_config(parsed["defaults"], page.train_type), standard_config({}, page.train_type))
                standard_config(parsed["edited"], page.train_type)
                self.assertEqual(
                    parsed["edited"],
                    dict(defaults, learning_rate=5e-7, gradient_checkpointing=False, resolution=800),
                )


if __name__ == "__main__":
    unittest.main()
