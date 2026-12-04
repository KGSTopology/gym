from mpi4py import MPI
from dolfinx import mesh

# 1. 3Dドメイン全体の設定 (X: 0〜130, Y: 0〜100, Z: 0〜10)
comm = MPI.COMM_WORLD
p_min = (0.0, 0.0, 0.0)
p_max = (130.0, 100.0, 10.0)
cell_type = mesh.CellType.tetrahedron

# 2. 周波数と音源設定
test_freqs = [125.0, 250.0, 500.0, 1000.0, 2000.0]
test_amplitude = 80.0  # [dB]
source_pos = (65.0, 50.0, 0.0)  # 音源位置 (X, Y, Z)

# 3. ターゲット領域の定義
# 全体領域 (0~130, 0~100, 0~10) から 中央の箱 (35~95, 35~65, 0~10) を除外
def target_region(x):
    outer = (
        (0.0 <= x[0]) & (x[0] <= 130.0) &
        (0.0 <= x[1]) & (x[1] <= 100.0) &
        (0.0 <= x[2]) & (x[2] <= 10.0)
    )
    inner = (
        (35.0 <= x[0]) & (x[0] <= 95.0) &
        (35.0 <= x[1]) & (x[1] <= 65.0) &
        (0.0 <= x[2]) & (x[2] <= 10.0)
    )
    return outer & (~inner)

output_dir = "./dist_3d_structure"
