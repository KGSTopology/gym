import os
import time
import numpy as np
from mpi4py import MPI
from dolfinx import mesh

import lib
import params


# 固定する制御点（条件を揃えるため変更不可とする点）
FIXED_END_POINT = (15.2, 2.0)


def build_symmetric_control_points(x_coords, y_vars, fixed_end_point=FIXED_END_POINT):
    """x=0.0 の重複を避けつつ、左右対称の制御点リストを生成する"""
    if len(x_coords) != len(y_vars):
        raise ValueError(
            f"x_coords ({len(x_coords)}) と y_vars ({len(y_vars)}) の長さが一致しません。"
        )

    right_points = list(zip(x_coords, y_vars))
    if fixed_end_point is not None:
        right_points.append(fixed_end_point)

    # 右側を反転して x 符号を反転（x == 0.0 は中央で重複しないよう除外）
    left_points = [(-float(x), float(y)) for x, y in reversed(right_points) if float(x) != 0.0]
    whole_points = [(float(x), float(y)) for x, y in left_points] + [
        (float(x), float(y)) for x, y in right_points
    ]
    return whole_points


def run_debug(
    y_test=None,
    freqs=None,
    output_dir="./debug_out",
    wall_reflectance=0.5,
    element_degree=2,
):
    comm = MPI.COMM_WORLD
    rank = comm.rank

    if y_test is None:
        y_test = params.y_init
    if freqs is None:
        freqs = [params.test_freqs[0]]

    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        print("=== DEBUG RUN START ===")
        print(f"MPI ranks      : {comm.size}")
        print(f"Domain bounds  : p_min={params.p_min}, p_max={params.p_max}")
        print(f"Source pos     : {params.source_pos}, amp={params.test_amplitude} dB")
        print(f"x_coords       : {params.x_coords}")
        print(f"y_test (free)  : {list(y_test)}")
        print(f"fixed_end_point: {FIXED_END_POINT}")
        print(f"Output dir     : {output_dir}")

    control_points = build_symmetric_control_points(
        params.x_coords, y_test, fixed_end_point=FIXED_END_POINT
    )

    if rank == 0:
        print(f"Control points ({len(control_points)} pts): {control_points}")

    # 1. メッシュ生成テスト（代表周波数で一度生成して構造・タグを確認）
    t0 = time.perf_counter()
    domain, cell_tags, facet_tags = lib.rho_fields_from_controls(
        control_points=control_points,
        freq=freqs[0],
        source_pos=params.source_pos,
        comm=comm,
    )
    t_mesh = time.perf_counter() - t0

    tdim = domain.topology.dim
    fdim = tdim - 1
    num_cells_local = domain.topology.index_map(tdim).size_local
    num_cells_global = comm.allreduce(num_cells_local, op=MPI.SUM)

    target_cells_local = len(cell_tags.find(30))
    target_cells_global = comm.allreduce(target_cells_local, op=MPI.SUM)

    wall_front_local = len(facet_tags.find(lib.WALL_TAG))
    wall_back_local = len(facet_tags.find(lib.WALL_BACK_TAG))
    wall_front_global = comm.allreduce(wall_front_local, op=MPI.SUM)
    wall_back_global = comm.allreduce(wall_back_local, op=MPI.SUM)

    if rank == 0:
        print(f"[Mesh] time={t_mesh:.3f}s | cells={num_cells_global} | target_cells(tag=30)={target_cells_global}")
        print(f"[Facets] wall_front(tag={lib.WALL_TAG})={wall_front_global}, wall_back(tag={lib.WALL_BACK_TAG})={wall_back_global}")

    if target_cells_global == 0:
        if rank == 0:
            print("WARNING: target_region (tag=30) に該当するセルが 0 件です。params.target_region とメッシュを確認してください。")

    # 2. 各周波数でヘルムホルツ解析＆XDMF出力テスト
    for idx, freq in enumerate(freqs):
        t1 = time.perf_counter()
        xdmf_path = os.path.join(output_dir, f"debug_f{int(round(freq))}Hz_{idx:02d}.xdmf")

        j_val = lib.solve_helmholtz_and_evaluate_perceptual_rms(
            domain=domain,
            facet_tags=facet_tags,
            cell_tags=cell_tags,
            freq=float(freq),
            source_pos=params.source_pos,
            amplitude_db=float(params.test_amplitude),
            wall_reflectance=float(wall_reflectance),
            element_degree=int(element_degree),
            output_filename=xdmf_path,
            step=idx,
        )
        t_solve = time.perf_counter() - t1

        if rank == 0:
            print(f"[Solve] freq={freq} Hz | J(dBA)={j_val:.4f} | time={t_solve:.3f}s | out={xdmf_path}")

    if rank == 0:
        print("=== DEBUG RUN FINISHED ===")


if __name__ == "__main__":
    # まずは先頭周波数（125 Hz）で1ケース確認。
    # 全周波数を確認したい場合は freqs=params.test_freqs に変更してください。
    run_debug(
        y_test=params.y_init,
        freqs=[params.test_freqs[0]],
        output_dir="./debug_out",
    )
