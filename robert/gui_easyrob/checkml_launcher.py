"""Run CheckML from the command line, or open its desktop workspace."""

import sys


def launch_gui(mode):
    """Load Qt only when the desktop interface is requested."""
    try:
        from robert.gui_easyrob.easyrob_launcher import main as gui_main
    except ImportError:
        from easyrob_launcher import main as gui_main
    return gui_main(mode=mode)


def main(argv=None):
    """Use CLI options for a full evaluation; no options open the desktop GUI."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return launch_gui(mode="checkml")

    from robert.robert import cli as run_workflow

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], "--checkml", *args]
        return run_workflow()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    sys.exit(main())
