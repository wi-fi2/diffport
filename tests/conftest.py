import os
import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def _have_toolchain() -> bool:
    from diffport.toolchain import find_clippy
    try:
        find_clippy()
    except RuntimeError:
        return False
    return shutil.which(os.environ.get("CXX", "clang++")) is not None


requires_toolchain = pytest.mark.skipif(not _have_toolchain(), reason="needs clang++ and clippy-driver")


@pytest.fixture(scope="session", autouse=True)
def _work_dir(tmp_path_factory):
    os.environ["DIFFPORT_WORK"] = str(tmp_path_factory.mktemp("work"))
