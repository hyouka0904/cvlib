"""Puts ``configs`` and ``benchmarks`` into the wheel as ``cvlib/share``, where ``cvlib.home.share_dir`` looks for them.
Everything else is in pyproject.toml."""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

HERE = Path(__file__).parent


class BuildWithConfigs(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return
        share = Path(self.build_lib) / "cvlib" / "share"
        shutil.rmtree(share, ignore_errors=True)
        for part in ("configs", "benchmarks/results", "benchmarks/paper.yaml"):
            source, target = HERE / part, share / part
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)


setup(cmdclass={"build_py": BuildWithConfigs})
