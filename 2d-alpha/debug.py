import os
import numpy as np
from scipy.optimize import differential_evolution

import lib
import params


# 条件を揃えるため変更不可とする制御点
FIXED_END_POINT = (15.2, 2.0)

step_counter = 0


def build_symmetric_control_points(x_coords, y_vars, fixed_end_point=FIXED_END_POINT):
    """x=0.0 の重複を避けつつ、左右対称の制御点リストを生成する"""
    if len(x_coords) != len(y_vars):
        raise ValueError(
            f"x_coords ({len(x_coords)}) と y_vars ({len(y_vars)}) の長さが一致しません。"
        )

    right_points = list(zip(x_coords, y_vars))
    if fixed_end_point is not None:
        right_points.append(fixed_end_point)

    # 右側を反転して x の符号を反転（x == 0.0 は中央で重複しないよう除外）
    left_points = [
        (-float(x), float(y)) for x, y in reversed(right_points) if float(x) != 0.0
    ]
    whole_points = [(float(x), float(y)) for x, y in left_points] + [
        (float(x), float(y)) for x, y in right_points
    ]
    return whole_points


def objective(y_vars):
    global step_counter

    control_points = build_symmetric_control_points(
        params.x_coords, y_vars, fixed_end_point=FIXED_END_POINT
    )

    os.makedirs(params.output_dir, exist_ok=True)
    filename = os.path.join(params.output_dir, f"step_{step_counter:03d}.xdmf")

    try:
        # 1. メッシュ生成
        domain, cell_tags, facet_tags = lib.rho_fields_from_controls(
            control_points=control_points,
            freq=params.test_freqs[0],
            source_pos=params.source_pos,
        )

        # 2. ヘルムホルツ解析 ＆ target_region(tag=30) 評価 ＆ XDMF出力
        J = lib.solve_helmholtz_and_evaluate_perceptual_rms(
            domain=domain,
            facet_tags=facet_tags,
            cell_tags=cell_tags,
            freq=params.test_freqs[0],
            source_pos=params.source_pos,
            amplitude_db=params.test_amplitude,
            output_filename=filename,
            step=step_counter,
        )

        print(
            f"Step {step_counter:03d} | y: {np.round(y_vars, 2)} -> J(dBA): {J:.4f}"
        )
        step_counter += 1
        return J

    except Exception as e:
        print(f"Step {step_counter:03d} Failed: {e}")
        return 1e6


def main():
    # params.y_init と params.x_coords の要素数を一致させてください
    # （例: x_coords = [0.0, 3.0, 6.0, 9.0, 12.0], y_init = [10.0, 10.0, 10.0, 10.0, 10.0]）
    if len(params.x_coords) != len(params.y_init):
        raise ValueError(
            f"params.x_coords ({len(params.x_coords)}) と params.y_init ({len(params.y_init)}) の長さを合わせてください。"
        )

    bounds = [(2.0, 12.0) for _ in params.y_init]
    res = differential_evolution(
        objective,
        bounds=bounds,
        strategy="best1bin",
        maxiter=50,          # 世代数（1世代あたりの評価数は popsize * 変数個数）
        popsize=15,          # 1世代あたりの個体数倍率
        mutation=(0.5, 1.0), # 突然変異率
        recombination=0.7,
        seed=42,
        disp=True,
    )

    print("=== OPTIMIZATION FINISHED ===")
    print("Best y_vars:", np.round(res.x, 4))
    print("Best control points:", build_symmetric_control_points(params.x_coords, res.x))
    print("Best J(dBA):", res.fun)


if __name__ == "__main__":
    main()
