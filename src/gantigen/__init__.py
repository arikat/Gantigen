"""gantigen -- structure-aware and dynamics-aware antibody generation via Conditional WGAN-GP."""

from importlib.metadata import version as _pkg_version, PackageNotFoundError

try:
    __version__ = _pkg_version("gantigen")
except PackageNotFoundError:
    __version__ = "0.0.0-dev"
