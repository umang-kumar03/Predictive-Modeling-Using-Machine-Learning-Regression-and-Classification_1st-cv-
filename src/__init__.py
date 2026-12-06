"""Thesis source package. Keras 3 backend: JAX by default when nothing else is configured
(Colab notebooks set KERAS_BACKEND=tensorflow before importing this package)."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")
