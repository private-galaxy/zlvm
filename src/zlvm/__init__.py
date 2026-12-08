from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version('zlvm')
except PackageNotFoundError:
    __version__ = 'unknown'
