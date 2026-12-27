import multiprocessing
import sys
from pathlib import Path

import pytest
from xdist.scheduler import LoadGroupScheduling
import psutil

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(autouse=True)
def no_langfuse_credentials(monkeypatch):
    """Tracing is on by default; keep every test offline whatever the shell has."""
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    # a real .env (python-dotenv, see crystalvision/simulation/llm/env.py) must
    # not put keys back
    monkeypatch.setenv("CRYSTALVISION_LOAD_DOTENV", "0")


@pytest.fixture(autouse=True)
def torch_may_use_every_algorithm():
    """Network players allow torch only deterministic algorithms, for the whole
    process. Other tests need some that are not."""
    yield
    torch = sys.modules.get("torch")
    if torch is not None and torch.are_deterministic_algorithms_enabled():
        torch.use_deterministic_algorithms(False)


@pytest.fixture(scope="session")
def require_local_data():
    """Skip integration tests that need the gitignored local dataset."""
    missing = [
        path
        for path in (DATA_DIR / "cards.json", DATA_DIR / "img", DATA_DIR / "model")
        if not path.exists()
    ]
    if missing:
        pytest.skip(f"Local card data is not available: {', '.join(map(str, missing))}")


# def pytest_addoption(parser):
#     parser.addoption("--tensorflow-cpus", action="store", default=1,
#                      help="Number of CPUs for TensorFlow tests")
#     parser.addoption("--torch-cpus", action="store", default=1,
#                      help="Number of CPUs for PyTorch tests")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "tensorflow: mark test to run with TensorFlow backend"
    )
    config.addinivalue_line("markers", "torch: mark test to run with PyTorch backend")
    config.addinivalue_line(
        "markers",
        "python_engine: replaces parts of the engine, which only the Python one allows",
    )
    # worker_id = os.environ.get("PYTEST_XDIST_WORKER")


def pytest_runtest_setup(item):
    if item.get_closest_marker("python_engine"):
        from crystalvision.simulation.engine import compiled

        if compiled.active():
            pytest.skip("the compiled engine's functions cannot be replaced")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    num_cpus = config.getoption("--numprocesses")
    if num_cpus is None or num_cpus == "auto":
        num_cpus = multiprocessing.cpu_count()
    elif num_cpus == "logical":
        num_cpus = psutil.cpu_count(logical=True)
    else:
        num_cpus = int(num_cpus)

    if num_cpus <= 1:
        return

    if num_cpus > 1:
        # cpus = {
        #     "tensorflow": int(config.getoption("--tensorflow-cpus")),
        #     "torch": int(config.getoption("--torch-cpus")),
        # }

        def check_keyword(kword, item):
            if kword in item.keywords:
                return True

            for keyword in item.keywords:
                if kword in keyword:
                    return True

            return False

        grouped_items = {}
        others = []
        for item in items:
            if check_keyword("tensorflow", item):
                key = "tensorflow"
            elif check_keyword("torch", item):
                key = "torch"
            else:
                others.append(item)
                continue

            setattr(item, "xfail", True)  # Mark as xfail initially

            item.add_marker(getattr(pytest.mark, key))
            item.add_marker(pytest.mark.xdist_group(key))
            # print(item.get_closest_marker("xdist_group"))

            grouped_items.setdefault(key, []).append(item)

        items.clear()
        for group in grouped_items.values():
            items.extend(group)
        items.extend(others)


class MyLoadGroupScheduling(LoadGroupScheduling):
    def _split_scope(self, nodeid):
        # TODO: How are the @group_name generated?
        if nodeid.endswith("tensorflow]"):
            return "tensorflow"

        if nodeid.endswith("torch]"):
            return "torch"

        return super()._split_scope(nodeid)


def pytest_xdist_make_scheduler(config, log):
    return MyLoadGroupScheduling(config, log)


# def pytest_xdist_setupnodes(config, specs):
#     num_cpus = config.getoption("--numprocesses")
#     if num_cpus is None or num_cpus == "auto":
#         num_cpus = multiprocessing.cpu_count()
#     elif num_cpus == "logical":
#         num_cpus = psutil.cpu_count(logical=True)
#     else:
#         num_cpus = int(num_cpus)

#     for spec in specs:
#         if spec.args is None:
#             spec.args = []
