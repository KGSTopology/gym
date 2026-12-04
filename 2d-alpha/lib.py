import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
from dolfinx.io import gmsh as fenics_gmsh
from dolfinx.fem import petsc
import gmsh
import ufl
import params
import os

def calculate_a_weighting(freq: float) -> float:
    """周波数 f [Hz] におけるA特性補正量 [dB] を計算する"""
    f2 = freq**2
    num = 12194.0**2 * f2**2
    den = (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    ra = num / den
    return 2.0 + 20.0 * np.log10(ra)

def solve_helmholtz_and_evaluate_perceptual_rms(
    domain: mesh.Mesh,
    facet_tags: mesh.MeshTags,
    cell_tags: mesh.MeshTags,
    freq: float,  # 周波数 [Hz]
    source_pos: tuple,  # 音源位置 (x0, y0, z0)
    amplitude_db: float = 80.0,  # 音源の振幅 (音量) [dB]
    c: float = 343.0,
    output_filename: str = None,
    step: int = 0,
) -> float:

    comm = domain.comm
    omega = 2.0 * np.pi * freq
    k_val = omega / c

    p0 = 2.0e-5
    p_amp = p0 * (10.0 ** (amplitude_db / 20.0))

    # --- 1. 3D空間での複素数表現用ベクトル空間 (実部, 虚部) の作成 ---
    V = fem.functionspace(domain, ("Lagrange", 1, (2,)))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    u_r, u_i = u[0], u[1]
    v_r, v_i = v[0], v[1]

    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)

    dx = ufl.Measure("dx", domain=domain)
    ds = ufl.Measure("ds", domain=domain)

    # 3D 弱形式（ヘルムホルツ方程式の領域内積分）
    a = (
        ufl.dot(ufl.grad(u_r), ufl.grad(v_r)) - (k_val**2) * u_r * v_r
        + ufl.dot(ufl.grad(u_i), ufl.grad(v_i)) - (k_val**2) * u_i * v_i
    ) * dx

    # 放射境界条件 (必要に応じて境界タスクに応じた Sommerfeld 条件などを追加可能)
    k_const = fem.Constant(domain, k_val)
    # 例として外周面（例: facet_tags等）に対する放射条件を組み込む場合はここで `ds` を指定

    # 3D ガウス音源
    x_spatial = ufl.SpatialCoordinate(domain)
    x0, y0, z0 = source_pos
    sigma = 0.5
    r_sq = (x_spatial[0] - x0) ** 2 + (x_spatial[1] - y0) ** 2 + (x_spatial[2] - z0) ** 2
    source_expr = p_amp * ufl.exp(-r_sq / (2.0 * sigma**2))

    L = (source_expr * v_r) * dx

    # 求解
    problem = petsc.LinearProblem(
        a,
        L,
        bcs=[],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="helmholtz_solver_3d_",
    )
    p_field = problem.solve()

    # --- 2. 物理的な RMS 音圧 [Pa] の計算 ---
    p_r_sol, p_i_sol = p_field[0], p_field[1]

    p_sq_form = fem.form((p_r_sol**2 + p_i_sol**2) * dx)
    vol_form = fem.form(1.0 * dx)

    total_p_sq = comm.allreduce(np.real(fem.assemble_scalar(p_sq_form)), op=MPI.SUM)
    total_vol = comm.allreduce(np.real(fem.assemble_scalar(vol_form)), op=MPI.SUM)

    p_rms_phys = np.sqrt(total_p_sq / total_vol)

    spl_dB = 20.0 * np.log10(p_rms_phys / p0) if p_rms_phys > 1e-12 else -120.0
    a_weight_dB = calculate_a_weighting(freq)
    spl_dBA = spl_dB + a_weight_dB

    # --- 3. Paraview用可視化出力 ---
    if output_filename is not None:
        V_scalar = fem.functionspace(domain, ("Lagrange", 1))

        p_abs = fem.Function(V_scalar, name="Pressure_Abs_Pa")
        expr_p_abs = fem.Expression(
            ufl.sqrt(p_r_sol**2 + p_i_sol**2),
            V_scalar.element.interpolation_points,
        )
        p_abs.interpolate(expr_p_abs)
        p_abs.x.scatter_forward()

        p_db = fem.Function(V_scalar, name="Pressure_Level_dB")
        p_abs_vals = p_abs.x.array
        p_db.x.array[:] = 20.0 * np.log10(np.maximum(p_abs_vals, 1e-12) / p0)
        p_db.x.scatter_forward()

        with io.XDMFFile(domain.comm, output_filename, "w") as xdmf:
            xdmf.write_mesh(domain)
            xdmf.write_function(p_db, step)

    return float(spl_dBA)


def build_3d_shell_with_openings(
    box_range,
    openings,
    y_vars,
    lc_domain: float = 3.0,
    lc_wall: float = 0.5,
    comm: MPI.Comm = MPI.COMM_WORLD
):
    """
    2つ目のプログラムから呼び出される3D形状・メッシュ生成関数
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.Tolerance", 1e-4)
    gmsh.option.setNumber("Mesh.Algorithm", 6)

    gmsh.model.add("sound_domain_3d")

    x_min, x_max = params.p_min[0], params.p_max[0]
    y_min, y_max = params.p_min[1], params.p_max[1]
    z_min, z_max = params.p_min[2], params.p_max[2]

    # 全体領域の3Dボックス作成
    domain_box = gmsh.model.occ.addBox(x_min, y_min, z_min, x_max - x_min, y_max - y_min, z_max - z_min)

    # 必要に応じて内部構造体や開口部のジオメトリ作成処理をここに記述
    gmsh.model.occ.synchronize()

    # Physical Group (model_to_mesh に必須)
    gmsh.model.addPhysicalGroup(3, [domain_box], 1, name="domain")
    outer_surfaces = [
        s[1] for s in gmsh.model.getBoundary([(3, domain_box)], oriented=False)
    ]
    gmsh.model.addPhysicalGroup(2, outer_surfaces, 2, name="outer")

    gmsh.option.setNumber("Mesh.MeshSizeMax", lc_domain)

    # メッシュ生成 (3D テトラhedron)
    gmsh.model.mesh.generate(3)

    # FEniCSxへのメッシュ変換
    partitioner = mesh.create_cell_partitioner(mesh.GhostMode.none)
    mesh_data = fenics_gmsh.model_to_mesh(
        gmsh.model, comm=comm, rank=0, gdim=3, partitioner=partitioner
    )

    domain = mesh_data.mesh
    facet_tags = mesh_data.facet_tags

    # ターゲット領域のセルタグ抽出
    target_cells = mesh.locate_entities(
        domain,
        domain.topology.dim,
        params.target_region
    )
    cell_values = np.full_like(target_cells, 30, dtype=np.int32)
    cell_tags = mesh.meshtags(domain, domain.topology.dim, target_cells, cell_values)

    gmsh.finalize()
    return domain, cell_tags, facet_tags
