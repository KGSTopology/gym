from mpi4py import MPI
from dolfinx import mesh

# ドメインメッシュを作成
comm = MPI.COMM_WORLD # MPIコミュニケータ
p_min = (-50.0, 0.0) # 領域の左下と右上の座標
p_max = (50.0, 20.0)
cell_type = mesh.CellType.triangle # 分割の方法

# 最適化する制御点（x = 0.0 〜 12.0 の5点）
x_coords = [0.0, 3.0, 6.0, 9.0, 12.0]
y_init   = [10.0, 10.0, 10.0, 10.0, 10.0]

# 座標を固定する制御点（右端のみ定義すれば左端は自動で対称になる）
fixed_end_point = (15.0, 2.0)

test_freqs = [125.0, 250.0, 500.0, 1000.0, 2000.0]
test_amplitude = 80.0 # [dB]
source_pos = (0.0, 1.0) # 音源位置 (x, y)

def target_region(x):
    return (16.0 <= x[0]) & (x[0] <= 49.0) & (1.0 <= x[1]) & (x[1] <= 10.0)

output_dir = "./dist"
