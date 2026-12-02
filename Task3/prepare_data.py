import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from transformers.generation.utils import GenerationMixin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--public", action="store_true")
    p.add_argument("--prefix-banks", action="store_true")
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()
    c = yaml.safe_load(Path(args.config).read_text())
    root = (Path(__file__).resolve().parent / c["data"]["root"]).resolve()
    public = args.public or not args.prefix_banks
    banks = args.prefix_banks or not args.public
    if public:
        subprocess.run([sys.executable, "scripts/setup_data.py", "--public"], cwd=root, check=True)
    if banks:
        if (root / c["data"]["prefix_bank"]).is_file():
            print("Supplied prefix banks already exist.")
            return
        original = GenerationMixin.generate

        def generate(self, *a, **kw):
            generator = kw.pop("generator", None)
            if generator is not None:
                torch.manual_seed(generator.initial_seed())
            return original(self, *a, **kw)

        GenerationMixin.generate = generate
        os.chdir(root)
        sys.argv = ["scripts/setup_data.py", "--prefix-banks"]
        runpy.run_path("scripts/setup_data.py", run_name="__main__")


if __name__ == "__main__":
    main()
