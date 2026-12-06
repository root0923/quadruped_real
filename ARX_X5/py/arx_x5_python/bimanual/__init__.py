import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))

def find_first_specific_so_file(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.startswith('arx_x5_python') and filename.endswith('.so'):
                return os.path.join(dirpath, filename)
    return None

so_file = find_first_specific_so_file(os.path.join(current_dir, 'api', 'arx_x5_python'))

if os.path.exists(so_file):
    sys.path.append(os.path.dirname(so_file))
else:
    raise FileNotFoundError(f"Shared library not found: {so_file}")

try:
    from .script.dual_arm import BimanualArm
    from .script.single_arm import SingleArm
except ImportError as e:
    raise ImportError(f"Failed to import Python modules: {e}")

__all__ = ['BimanualArm', 'SingleArm', 'arx_x5_python']
