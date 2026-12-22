import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
from dolfinx.io import gmsh as fenics_gmsh
from dolfinx.fem import petsc
import gmsh
import ufl
import params
import os

WALL_TAG = 10       # 壁の片面
WALL_BACK_TAG = 11  # Crack で複製された壁の反対面
OPEN_TAG = 2        # 放射境界

SOURCE_SIGMA = 0.15  # ガウス音源の幅 [m]（ソルバとメッシュ細分化で共有）

def lc_from_freq(freq: float, c: float = 343.0, points_per_wavelength: float = 5.0) -> float:
    """周波数 f [Hz] の波長を points_per_wavelength 要素で分割する要素サイズ [m]

    既定の 5要素/波長は 2次要素 (element_degree=2) 前提。
    125 Hz では細かいメッシュの解に対し J の誤差 0.1 dB 未満。
    """
    return c / freq / points_per_wavelength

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
    source_pos: tuple,  # 音源位置 (x0, y0)
    amplitude_db: float = 96.0,  # 音源の振幅 (音量) [dB]
    c: float = 343.0,
    wall_reflectance: float = 0.5,  # 壁のエネルギー反射率 |R|^2 (垂直入射, 0 < r <= 1)
    element_degree: int = 2,  # 有限要素の次数 (lc_from_freq の既定 5要素/波長は 2次前提)
    output_filename: str = None,
    step: int = 0,
) -> float:

    comm = domain.comm
    omega = 2.0 * np.pi * freq
    k_val = omega / c

    p0 = 2.0e-5
    p_amp = p0 * (10.0 ** (amplitude_db / 20.0))

    # --- 1. 実部・虚部を表現するため 2次元ベクトル空間 (実部, 虚部) を作成 ---
    V = fem.functionspace(domain, ("Lagrange", element_degree, (2,)))

    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    u_r, u_i = u[0], u[1]
    v_r, v_i = v[0], v[1]

    # メッシュ情報と境界測度の準備
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)

    # 放射境界 (ds(2))：下端(y_min)以外の外周。
    # 壁は Crack により外部境界になっているため、外周の座標で判定して壁を除外する
    x_min, y_min = params.p_min
    x_max, y_max = params.p_max
    eps = 1e-5
    open_facets = mesh.locate_entities_boundary(
        domain,
        fdim,
        lambda x: (np.abs(x[0] - x_min) < eps)
        | (np.abs(x[0] - x_max) < eps)
        | (np.abs(x[1] - y_max) < eps),
    )

    # 放射境界と壁(両面)のタグを統合
    wall_front = facet_tags.find(WALL_TAG)
    wall_back = facet_tags.find(WALL_BACK_TAG)
    all_facets = np.concatenate([open_facets, wall_front, wall_back]).astype(np.int32)
    all_values = np.concatenate([
        np.full(len(open_facets), OPEN_TAG, dtype=np.int32),
        np.full(len(wall_front), WALL_TAG, dtype=np.int32),
        np.full(len(wall_back), WALL_BACK_TAG, dtype=np.int32),
    ])
    order = np.argsort(all_facets)
    facet_tag_bc = mesh.meshtags(domain, fdim, all_facets[order], all_values[order])

    dx = ufl.Measure("dx", domain=domain)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tag_bc)

    # 弱形式（領域内）
    a = (
        ufl.dot(ufl.grad(u_r), ufl.grad(v_r))
        - (k_val**2) * u_r * v_r
        + ufl.dot(ufl.grad(u_i), ufl.grad(v_i))
        - (k_val**2) * u_i * v_i
    ) * dx

    # 上・右・左の開放境界における Sommerfeld 放射境界条件 (-i k p v)
    k_const = fem.Constant(domain, k_val)
    a += (-k_const * u_i * v_r + k_const * u_r * v_i) * ds(OPEN_TAG)

    # 壁面のインピーダンス境界条件 dp/dn = -i k beta p (両面)
    # 垂直入射の振幅反射係数 R = (1 - beta) / (1 + beta) から beta を決める
    if not 0.0 < wall_reflectance <= 1.0:
        raise ValueError("wall_reflectance must be in (0, 1]")
    R_amp = np.sqrt(wall_reflectance)
    beta = (1.0 - R_amp) / (1.0 + R_amp)
    if beta > 0.0:
        k_beta = fem.Constant(domain, k_val * beta)
        a += (-k_beta * u_i * v_r + k_beta * u_r * v_i) * (
            ds(WALL_TAG) + ds(WALL_BACK_TAG)
        )

    # ガウス音源
    x_spatial = ufl.SpatialCoordinate(domain)
    x0, y0 = source_pos
    sigma = SOURCE_SIGMA
    r_sq = (x_spatial[0] - x0) ** 2 + (x_spatial[1] - y0) ** 2
    source_expr = p_amp * ufl.exp(-r_sq / (2.0 * sigma**2))

    # 音源（実部のみに入力）
    L = (source_expr * v_r) * dx

    # 求解
    problem = petsc.LinearProblem(
        a,
        L,
        bcs=[],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="helmholtz_solver_",
    )
    p_field = problem.solve()

    # --- 2. 物理的な RMS 音圧 [Pa] の計算 ---
    p_r_sol, p_i_sol = p_field[0], p_field[1]

    # 領域全体 (dx) での |p|^2 の体積積分
    p_sq_form = fem.form((p_r_sol**2 + p_i_sol**2) * dx)
    vol_form = fem.form(1.0 * dx)

    total_p_sq = comm.allreduce(
        np.real(fem.assemble_scalar(p_sq_form)), op=MPI.SUM
    )
    total_vol = comm.allreduce(
        np.real(fem.assemble_scalar(vol_form)), op=MPI.SUM
    )

    p_rms_phys = np.sqrt(total_p_sq / total_vol)  # 領域内の実効音圧 [Pa]

    # --- 3. 音圧レベル (SPL [dB]) および 聴覚補正 (dBA) の計算 ---
    spl_dB = (
        20.0 * np.log10(p_rms_phys / p0) if p_rms_phys > 1e-12 else -120.0
    )
    a_weight_dB = calculate_a_weighting(freq)
    spl_dBA = spl_dB + a_weight_dB  # A特性補正後の音圧レベル [dBA]

    # === Paraview用に可視化 ===
    if output_filename is not None:
        V_scalar = fem.functionspace(domain, ("Lagrange", 1))

        # 音圧絶対値 |p| [Pa]
        p_abs = fem.Function(V_scalar, name="Pressure_Abs_Pa")
        expr_p_abs = fem.Expression(
            ufl.sqrt(p_r_sol**2 + p_i_sol**2),
            V_scalar.element.interpolation_points,
        )
        p_abs.interpolate(expr_p_abs)
        p_abs.x.scatter_forward()

        # 音圧レベル Lp [dB SPL]
        p_db = fem.Function(V_scalar, name="Pressure_Level_dB")
        p_abs_vals = p_abs.x.array
        p_db.x.array[:] = 20.0 * np.log10(np.maximum(p_abs_vals, 1e-12) / p0)
        p_db.x.scatter_forward()

        # メッシュと音圧フィールドの書き出し
        with io.XDMFFile(domain.comm, output_filename, "w") as xdmf:
            xdmf.write_mesh(domain)
            xdmf.write_function(p_db, step)

        # 壁面メッシュへの書き出し処理
        wall_facets = facet_tags.find(WALL_TAG)
        if len(wall_facets) > 0:
            wall_mesh, _, _, _ = mesh.create_submesh(
                domain, domain.topology.dim - 1, wall_facets
            )

            dir_name, base_name = os.path.split(output_filename)
            wall_filename = os.path.join(dir_name, f"wall_{base_name}")

            with io.XDMFFile(domain.comm, wall_filename, "w") as xdmf_wall:
                xdmf_wall.write_mesh(wall_mesh)

                V_wall = fem.functionspace(wall_mesh, ("Lagrange", 1))
                j_func = fem.Function(V_wall, name="Wall_J_dBA")

                # 壁面全節点に計算した評価値 spl_dBA を全代入
                j_func.x.array[:] = spl_dBA
                j_func.x.scatter_forward()

                xdmf_wall.write_function(j_func, step)

    return float(spl_dBA)

def rho_fields_from_controls(
    control_points: list,
    freq: float = None,        # 解析周波数 [Hz]。lc_domain 未指定時に波長から要素サイズを決める
    lc_domain: float = None,   # 領域全体のメッシュサイズ (未指定なら 1波長あたり10要素)
    lc_wall: float = None,     # 壁周辺のメッシュサイズ (未指定なら lc_domain)
    source_pos: tuple = None,  # 音源位置 (未指定なら params.source_pos)
    lc_source: float = SOURCE_SIGMA / 4,  # 音源周辺のメッシュサイズ (ガウス幅より十分小さく)
    comm: MPI.Comm = MPI.COMM_WORLD
):
    if lc_domain is None:
        if freq is None:
            raise ValueError("freq か lc_domain のどちらかを指定してください")
        lc_domain = lc_from_freq(freq)
    if lc_wall is None:
        lc_wall = lc_domain
    if source_pos is None:
        source_pos = params.source_pos

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)

    # --- エラー回路回避用オプション ---
    # 1. 幾何交差のトレランス（許容誤差）を少し緩める
    gmsh.option.setNumber("Geometry.Tolerance", 1e-4)

    # 2. メッシュ分割アルゴリズム: 1=MeshAdapt, 6=Frontal-Delaunay (エラーに最も強い)
    gmsh.option.setNumber("Mesh.Algorithm", 6)

    # 3. 1Dメッシュ（曲線）の分解能を高めて Edge Recovery エラーを防止
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 20) # 曲線に沿って細分化

    # 4. サイズは下のバックグラウンド場で一元管理する。点サイズや境界からの補間を切り、
    #    壁の形状によって音源付近のメッシュが変わらないようにする
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

    gmsh.model.add("sound_domain_robust")

    x_min, y_min = params.p_min
    x_max, y_max = params.p_max
    width = x_max - x_min
    height = y_max - y_min

    # 1. 領域と壁の作成
    rect = gmsh.model.occ.addRectangle(x_min, y_min, 0, width, height)
    wall_pts = [gmsh.model.occ.addPoint(pt[0], pt[1], 0) for pt in control_points]
    wall_curve = gmsh.model.occ.addBSpline(wall_pts)

    gmsh.model.occ.synchronize()

    # 2. 領域内に壁の曲線を埋め込み
    gmsh.model.mesh.embed(1, [wall_curve], 2, rect)

    # 3. Physical Group の割り当て（タグ重複防止のため -1 を使用）
    gmsh.model.addPhysicalGroup(2, [rect], 1, name="domain")
    gmsh.model.addPhysicalGroup(1, [wall_curve], WALL_TAG, name="wall")

    # 4. メッシュサイズ場の設定と生成
    field = gmsh.model.mesh.field

    # 音源: 中心から 4σ 以内は lc_source に固定し、そこから lc_domain へ徐々に粗くする
    f_src_dist = field.add("MathEval")
    field.setString(
        f_src_dist, "F",
        f"Sqrt((x-({source_pos[0]}))^2 + (y-({source_pos[1]}))^2)",
    )
    f_src = field.add("Threshold")
    field.setNumber(f_src, "InField", f_src_dist)
    field.setNumber(f_src, "SizeMin", lc_source)
    field.setNumber(f_src, "SizeMax", lc_domain)
    field.setNumber(f_src, "DistMin", 4 * SOURCE_SIGMA)
    field.setNumber(f_src, "DistMax", 4 * SOURCE_SIGMA + 10 * lc_domain)

    # 壁: 曲線からの距離で lc_wall を与える
    f_wall_dist = field.add("Distance")
    field.setNumbers(f_wall_dist, "CurvesList", [wall_curve])
    field.setNumber(f_wall_dist, "Sampling", 500)
    f_wall = field.add("Threshold")
    field.setNumber(f_wall, "InField", f_wall_dist)
    field.setNumber(f_wall, "SizeMin", lc_wall)
    field.setNumber(f_wall, "SizeMax", lc_domain)
    field.setNumber(f_wall, "DistMin", lc_wall)
    field.setNumber(f_wall, "DistMax", lc_wall + 5 * lc_domain)

    f_min = field.add("Min")
    field.setNumbers(f_min, "FieldsList", [f_src, f_wall])
    field.setAsBackgroundMesh(f_min)

    gmsh.model.mesh.generate(2)

    # 壁の節点を複製して厚さゼロの「切れ目」にする（両端点は共有のまま）。
    # これで壁を挟んだ圧力が不連続になり、壁面が両面とも外部境界として扱える
    gmsh.plugin.setNumber("Crack", "Dimension", 1)
    gmsh.plugin.setNumber("Crack", "PhysicalGroup", WALL_TAG)
    gmsh.plugin.setNumber("Crack", "NewPhysicalGroup", WALL_BACK_TAG)
    gmsh.plugin.run("Crack")
    # dolfinx は連番の節点番号を要求するため振り直す
    gmsh.model.mesh.renumberNodes()
    gmsh.model.mesh.renumberElements()

    # 5. FEniCSx メッシュおよび Tags の抽出
    partitioner = mesh.create_cell_partitioner(mesh.GhostMode.none)
    mesh_data = fenics_gmsh.model_to_mesh(
        gmsh.model, comm=comm, rank=0, gdim=2, partitioner=partitioner
    )

    domain = mesh_data.mesh

    target_cells = mesh.locate_entities(
        domain,
        domain.topology.dim,
        params.target_region
    )

    # 3. セル用の Meshtags を作成して タグ「30」を付与
    cell_values = np.full_like(target_cells, 30, dtype=np.int32)
    cell_tags = mesh.meshtags(domain, domain.topology.dim, target_cells, cell_values)

    facet_tags = mesh_data.facet_tags

    gmsh.finalize()
    return domain, cell_tags, facet_tags

def right_side_cp_to_whole(right_side):
    """右側半分の制御点から全体の座標を生成する。

    Parameters
    ----------
    right_side : ndarray of shape (n_control, 2)
        原点座標に対する右半分の制御点[x, y]列のパラメータ
    origin_coord : ndarray of shape (2)
        原点座標[x, y]

    Returns
    -------
    ndarray
        全体の座標
    """

    left_side = right_side[::-1] * [-1, 1]  # 右半分の制御点のx座標を反転して左半分にする
    if left_side[-1][0] == 0:
        left_side = left_side[:-1]  # 原点座標が0の場合は除去
    coords = np.concatenate((left_side, right_side))

    # 原点座標を変更
    return coords
