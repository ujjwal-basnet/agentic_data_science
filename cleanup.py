"""Cleanup utilities for resetting experiment state."""

import os
import shutil


def reset_workspace(
    clean_experiments: bool = True,
    clean_outputs: bool = True,
    clean_notebooks: bool = True,
    clean_logs: bool = True,
    verbose: bool = True,
) -> dict:
    """Reset all experiment artifacts from previous runs.

    Args:
        clean_experiments: Remove experiments/ directory
        clean_outputs: Remove outputs/ directory
        clean_notebooks: Remove notebooks/ directory
        clean_logs: Remove mcp_log.jsonl
        verbose: Print cleanup actions

    Returns:
        Dict with counts of removed files/directories
    """
    stats = {"files_removed": 0, "dirs_removed": 0, "space_freed_bytes": 0}

    def get_size(path: str) -> int:
        total = 0
        if os.path.isfile(path):
            total = os.path.getsize(path)
        elif os.path.isdir(path):
            for dirpath, dirnames, filenames in os.walk(path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if os.path.exists(fp):
                        total += os.path.getsize(fp)
        return total

    def safe_remove(path: str, is_dir: bool = False):
        if not os.path.exists(path):
            return 0, 0

        size = get_size(path)
        files_count = 0
        dirs_count = 0

        if is_dir:
            shutil.rmtree(path)
            dirs_count = 1
        else:
            os.remove(path)
            files_count = 1

        return files_count, dirs_count, size

    if clean_experiments and os.path.exists("experiments"):
        fc, dc, sz = safe_remove("experiments", is_dir=True)
        stats["files_removed"] += fc
        stats["dirs_removed"] += dc
        stats["space_freed_bytes"] += sz
        if verbose:
            print(f"  Removed experiments/ ({sz / 1024:.1f} KB freed)")

    if clean_outputs and os.path.exists("outputs"):
        fc, dc, sz = safe_remove("outputs", is_dir=True)
        stats["files_removed"] += fc
        stats["dirs_removed"] += dc
        stats["space_freed_bytes"] += sz
        if verbose:
            print(f"  Removed outputs/ ({sz / 1024:.1f} KB freed)")

    if clean_notebooks and os.path.exists("notebooks"):
        try:
            fc, dc, sz = safe_remove("notebooks", is_dir=True)
            stats["files_removed"] += fc
            stats["dirs_removed"] += dc
            stats["space_freed_bytes"] += sz
            if verbose:
                print(f"  Removed notebooks/ ({sz / 1024:.1f} KB freed)")
        except Exception as e:
            if verbose:
                print(f"  Could not remove notebooks/: {e}")

    if clean_logs and os.path.exists("mcp_log.jsonl"):
        fc, dc, sz = safe_remove("mcp_log.jsonl")
        stats["files_removed"] += fc
        stats["space_freed_bytes"] += sz
        if verbose:
            print(f"  Removed mcp_log.jsonl ({sz / 1024:.1f} KB freed)")

    if verbose:
        total_kb = stats["space_freed_bytes"] / 1024
        print(f"\nWorkspace reset complete:")
        print(f"  Files removed: {stats['files_removed']}")
        print(f"  Dirs removed: {stats['dirs_removed']}")
        print(f"  Space freed: {total_kb:.1f} KB")

    return stats


def recreate_directories():
    """Recreate clean experiment directories."""
    dirs = ["experiments", "outputs", "notebooks"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    print("Resetting workspace...")
    reset_workspace()
    recreate_directories()
    print("\nReady for new analysis.")
