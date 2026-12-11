import importlib.util
import os

# Helixer's pretrained .h5 models use Keras 2 serialization; when tf_keras is installed
# (TensorFlow 2.16+), route `tensorflow.keras` through `tf_keras`.
if importlib.util.find_spec("tf_keras") is not None:
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
