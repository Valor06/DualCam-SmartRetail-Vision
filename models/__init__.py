"""Inference wrappers (detector / ReID extractor).

Modules are imported lazily by callers to avoid pulling in heavy
dependencies (ultralytics, onnxruntime) when only one of them is needed.
"""
