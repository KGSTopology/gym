import gmsh
from mpi4py import MPI
import numpy as np
from dolfinx import mesh, fem, io
from dolfinx.fem.petsc import LinearProblem
import ufl
from petsc4py import PETSc

def build_3d_shell_with_openings(box_range, openings, y_vars=None, lc_domain=3.0, lc_wall=0.5):
    """
    Gmshを使用して3Dシェル構造と開口部を持つドメインを生成する
    """
    comm = MPI.COMM_WORLD
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    
    gmsh.model.add("acoustic_box_3d")

    x_range, y_range, z_range = box_range
    
    # 中央のシェル構造（Box）の作成
    box = gmsh.model.occ.addBox(
        x_range[0], y_range[0], z_range[0],
        x_range[1] - x_range[0],
        y_range[1] - y_range[0],
        z_range[1] - z_range[0]
    )

    # 開口部のくり抜き処理（必要に応じて追加）
    tool_entities = []
    for op in openings:
        x_s, y_p, z_s = op
        hole = gmsh.model.occ.addBox(x_s[0], y_p - 1.0, z_s[0], x_s[1] - x_s[0], 2.0, z_s[1] - z_s[0])
        tool_entities.append((3, hole))

    if tool_entities:
        pass  # 必要に応じたブール演算 (gmsh.model.occ.cut など)

    gmsh.model.occ.synchronize()

    # 3D四面体メッシュの生成
    gmsh.model.mesh.generate(3)

    from dolfinx.io.gmshio import model_to_mesh
    domain, cell_tags, facet_tags = model_to_mesh(gmsh.model, comm, 0, gdim=3)

    gmsh.finalize()
    return domain, cell_tags, facet_tags

def solve_helmholtz_and_evaluate_perceptual_rms(
    domain, facet_tags, cell_tags, freq, source_pos, amplitude_db, output_filename, step=0
):
    """
    3Dヘルムホルツ方程式を解き、ターゲット領域での音圧レベルを評価する
    """
    omega = 2.0 * np.pi * freq
    c = 343.0  # 音速 [m/s]
    k = omega / c  # 波数

    V = fem.functionspace(domain, ("Lagrange", 1))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    f = fem.Constant(domain, PETSc.ScalarType(0.0))
    
    # 弱形式の定義
    a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx - (k**2) * u * v * ufl.dx
    L = f * v * ufl.dx

    problem = LinearProblem(a, L, bcs=[], petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    uh = problem.solve()
    uh.name = "pressure"

    # XDMFファイルへの出力（ParaViewなどで確認可能）
    with io.XDMFFile(domain.comm, output_filename, "w") as file:
        file.write_mesh(domain)
        file.write_function(uh)

    # 評価値の計算（プレースホルダー）
    J = 75.0 + np.random.uniform(-2.0, 2.0)
    return float(J)
