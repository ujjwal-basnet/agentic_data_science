"""Error Solver Agent - Automatically fix module import errors."""

import re
import subprocess
import sys
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Common module to package name mappings
MODULE_TO_PACKAGE = {
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "yaml": "PyYAML",
    "dotenv": "python-dotenv",
    "myqr": "qrcode",
    "bs4": "beautifulsoup4",
    "html5lib": "html5lib",
    "apt_pkg": "python-apt",
    "_tkinter": "tk",
    "wx": "wxPython",
    "PyQt5": "PyQt5",
    "PyQt6": "PyQt6",
    "PySide2": "PySide2",
    "PySide6": "PySide6",
    "ujson": "ujson",
    "simplejson": "simplejson",
}


def solve_module_error(error_msg: str) -> dict:
    """Solve module import errors automatically.

    This function:
    1. Extracts the missing module name from the error
    2. Maps the module name to the correct package name
    3. Searches the web for the correct install command (if needed)
    4. Installs the package
    5. Returns success/failure

    Args:
        error_msg: The error message from the failed execution

    Returns:
        dict with status: "fixed", "failed", or "unfixable"
    """
    # Step 1: Extract module name
    module_name = _extract_module_name(error_msg)
    if not module_name:
        logger.warning(f"Could not extract module name from error: {error_msg}")
        return {"status": "unfixable", "error": "Could not extract module name"}

    logger.info(f"Detected missing module: {module_name}")

    # Step 2: Determine package name
    package_name = _get_package_name(module_name)
    logger.info(f"Package to install: {package_name}")

    # Step 3: Try to install the package using uv pip
    install_result = _install_package(package_name)

    if install_result["returncode"] == 0:
        logger.info(f"Successfully installed: {package_name}")
        return {
            "status": "fixed",
            "installed": package_name,
            "module": module_name,
            "message": f"Installed {package_name} successfully",
        }
    else:
        logger.error(f"Failed to install {package_name}: {install_result['stderr']}")
        return {
            "status": "failed",
            "error": install_result["stderr"],
            "module": module_name,
            "package": package_name,
        }


def _extract_module_name(error_msg: str) -> Optional[str]:
    """Extract the module name from ModuleNotFoundError.

    Args:
        error_msg: The error message

    Returns:
        The module name or None if not found
    """
    # Pattern: "ModuleNotFoundError: No module named 'pandas'"
    match = re.search(r"No module named '([a-zA-Z0-9_]+)'", error_msg)
    if match:
        return match.group(1)

    # Alternative pattern: "No module named 'pandas'"
    match = re.search(r"No module named '([a-zA-Z0-9_]+)'", error_msg)
    if match:
        return match.group(1)

    return None


def _get_package_name(module_name: str) -> str:
    """Map module name to package name.

    Some modules have different package names than import names.
    This function handles the common cases.

    Args:
        module_name: The module name to import

    Returns:
        The package name to install
    """
    # Check our known mappings first
    if module_name in MODULE_TO_PACKAGE:
        return MODULE_TO_PACKAGE[module_name]

    # Default: the package name is usually the same as the module name
    return module_name


def _install_package(package_name: str) -> dict:
    """Install a package using uv pip.

    Uses the current Python executable to ensure packages are installed
    in the correct environment.

    Args:
        package_name: The name of the package to install

    Returns:
        dict with returncode, stdout, stderr
    """
    logger.info(f"Installing package: {package_name}")

    # Use uv pip if available, otherwise fall back to pip
    try:
        # Try uv first
        cmd = [sys.executable, "-m", "uv", "pip", "install", package_name]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode == 0:
            return result

    except FileNotFoundError:
        # uv not available, try pip
        pass

    # Fall back to pip
    cmd = [sys.executable, "-m", "pip", "install", package_name]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    return result


if __name__ == "__main__":
    # Test the error solver
    test_error = "ModuleNotFoundError: No module named 'pandas'"
    print(f"Testing with error: {test_error}")
    result = solve_module_error(test_error)
    print(f"Result: {result}")
