"""Starts an Agent Lightning hydra entrypoint. Shim: hydra 1.3.2 fails on Python 3.14.7's argparse ("badly formed help string"), so the help check is
skipped. Not needed on Python 3.12 or 3.13."""
import argparse, runpy, sys
argparse.ArgumentParser._check_help = lambda self, action: None
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__")
