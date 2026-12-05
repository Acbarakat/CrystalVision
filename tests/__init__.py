import os
import pytest
import importlib


@pytest.fixture(scope="session", params=["tensorflow", "torch"])
def backend(request):
    if request.param == "tensorflow":
        pytest.importorskip("tensorflow", reason="TensorFlow backend is not installed")

    os.environ["KERAS_BACKEND"] = request.param
    import keras

    importlib.reload(keras)
    assert keras.backend.backend() == request.param, keras.backend.backend()
    yield request.param
