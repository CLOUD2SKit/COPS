"""
COPS GUI Application - Entry Point

Main entry point for the COPS Browser GUI when running as a module.
"""

import sys
import argparse

from .main_window import COPSBrowserApp


def main():
    """Main entry point for the COPS Browser GUI."""
    parser = argparse.ArgumentParser(
        description="COPS Browser - GUI for visualizing COPS output data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Launch the GUI:
    cops-browser
    
  Load a file on startup:
    cops-browser /path/to/cops_output.nc
        """
    )
    parser.add_argument(
        'filepath',
        nargs='?',
        default=None,
        help='Path to COPS SPIF output file to load'
    )
    
    args = parser.parse_args()
    
    # Create and run application
    app = COPSBrowserApp(sys.argv, filepath=args.filepath)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
