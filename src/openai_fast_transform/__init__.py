"""An exact, compiled replacement for the openai SDK's request transform.

Call :func:`install` once, before the first request.
"""

from openai_fast_transform._transform import install

__all__ = ["install"]
