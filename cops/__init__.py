# __init__.py
# SPDX-License-Identifier: GPL-3.0-or-later

# Import submodules to make them accessible when the package is imported
from .__version__ import __version__
from ._logging import (
    configure_default_logging as _configure_default_logging,
    configure_logging,
    environment_flag as _environment_flag,
    environment_log_level as _environment_log_level,
)
from datetime import datetime

__all__ = [
    '__version__',
    'configure_logging',
    'io',
    'variables',
    'analysis',
    'plot',
    'config',
    'utils',
]

def __getattr__(name):
    if name in ('io', 'variables', 'analysis', 'plot', 'config', 'utils'):
        import importlib
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Define ANSI color codes for colored letters
WHITE  = "\033[1;97m" # bold
RED    = "\033[1;91m"
GREEN  = "\033[1;92m"
YELLOW = "\033[1;93m"
BLUE   = "\033[1;94m"
RESET  = "\033[0m"

_current_year = datetime.now().year
_year_range = f"2024-{_current_year}" if _current_year > 2024 else "2024"

# Center dynamic text within the 56-character inner width of the banner
_version_line = f"(Version {__version__})".center(56)
_copyright_line = f"Copyright (C) {_year_range}".center(56)

_copyright_text = f"""
**********************************************************
*{WHITE}           {RED} CCCCC   {GREEN} OOOOO   {YELLOW}PPPPPPP   {BLUE} SSSSSSS {WHITE}__|__ {RESET}  *
*{WHITE}    _ .    {RED}CC   CC  {GREEN}OO   OO  {YELLOW}PP    PP  {BLUE}SS    {WHITE}--*-(_)-*--{RESET}*
*{WHITE}  (  _ )_  {RED}CC       {GREEN}OO   OO  {YELLOW}PPPPPPP   {BLUE} SSSSSSS {RESET}        *
*{WHITE}(_  _(_ ,) {RED}CC   CC  {GREEN}OO   OO  {YELLOW}PP        {BLUE}       SS{RESET}        *
*{WHITE}           {RED} CCCCC   {GREEN} OOOOO   {YELLOW}PP        {BLUE} SSSSSSS {RESET}        *
**********************************************************
*          {RED}C{RESET}LOUD {GREEN}O{RESET}AP {YELLOW}P{RESET}ROCESSING {BLUE}S{RESET}OFTWARE ({RED}C{GREEN}O{YELLOW}P{BLUE}S{RESET})          *
*{_version_line}*
*{_copyright_line}*
**********************************************************
* This software is free: You may redistribute and/or     *
* modify it under the terms of the GNU General Public    *
* License version 3 or any later version                 *
* (GPL-3.0-or-later).                                    *
*                                                        *
* This software is distributed "AS IS", WITHOUT ANY      *
* WARRANTY; without even the implied warranty of         *
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.   *
* See the GPL-3.0-or-later license for more details:     *
* https://www.gnu.org/licenses/gpl-3.0.html              *
**********************************************************
"""

from os import environ as _environ
from multiprocessing import current_process as _current_process

_configure_default_logging(level=_environment_log_level())
_show_banner = _environment_flag("COPS_SHOW_BANNER", default=True)

if (
    _show_banner
    and _current_process().name == "MainProcess"
    and "PYTEST_CURRENT_TEST" not in _environ
):
    print(_copyright_text)
