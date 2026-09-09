import h5py
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
filepath = PROJECT_ROOT / "data" / "FY3C_VSM_2020_1.1-2" / "FY3C_MWRIX_GBAL_L2_VSM_MLT_ESD_20200101_POAD_025KM_MS.HDF"

def print_structure(name, obj):
    """递归打印HDF5文件结构"""
    if isinstance(obj, h5py.Dataset):
        print(f"  [Dataset] {name}")
        print(f"    shape={obj.shape}, dtype={obj.dtype}")
        # 打印属性
        for key, val in obj.attrs.items():
            print(f"    attr: {key} = {val}")
    elif isinstance(obj, h5py.Group):
        print(f"[Group] {name}")
        for key, val in obj.attrs.items():
            print(f"  attr: {key} = {val}")

with h5py.File(filepath, 'r') as f:
    print("=" * 70)
    print("HDF5 文件结构")
    print("=" * 70)
    f.visititems(print_structure)
    
    print("\n" + "=" * 70)
    print("根级属性 (File-level Attributes)")
    print("=" * 70)
    for key, val in f.attrs.items():
        print(f"  {key} = {val}")
