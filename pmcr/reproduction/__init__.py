"""SSL-ALPNet reproduction package for the CHAOS T2SPIR baseline.

Sub-modules are intentionally not imported here: :mod:`pmcr.reproduction.model`
and :mod:`pmcr.reproduction.preprocess` pull in the heavy torchvision / medical
stack, so callers import the module they need (``from pmcr.reproduction import
train``, ``python -m pmcr.reproduction --help``).
"""
