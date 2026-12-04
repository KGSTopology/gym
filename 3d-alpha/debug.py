from scipy.optimize import differential_evolution
import lib
import params
import os
import numpy as np

step_counter = 0

def objective(y_vars):
    global step_counter
    filename = os.path.join(params.output_dir, f"step_{step_counter:03d}.xdmf")

    try:
        # 1. 3D構造物とメッシュの生成
        # (35~95, 35~65, 0~10 の底面なしシェル + 4つの開口部を含む形状をライブラリ側で構築)
        domain, cell_tags, facet_tags = lib.build_3d_shell_with_openings(
            box_range=((35.0, 95.0), (35.0, 65.0), (0.0, 10.0)),
            openings=[
                ((50.0, 52.0), 65.0, (0.0, 2.0)),  # Y=65の壁面の穴1
                ((78.0, 80.0), 65.0, (0.0, 2.0)),  # Y=65の壁面の穴2
                ((50.0, 52.0), 35.0, (0.0, 2.0)),  # Y=35の壁面の穴1
                ((78.0, 80.0), 35.0, (0.0, 2.0)),  # Y=35の壁面の穴2
            ],
            y_vars=y_vars,  # 最適化する変数（必要に応じて形状の微調整に使用）
            lc_domain=3.0,
            lc_wall=0.5
        )

        # 2. 3Dヘルムホルツ方程式の求解 ＆ ターゲット領域での音圧評価
        J = lib.solve_helmholtz_and_evaluate_perceptual_rms(
            domain=domain,
            facet_tags=facet_tags,
            cell_tags=cell_tags,
            freq=params.test_freqs[0],
            source_pos=params.source_pos,
            amplitude_db=params.test_amplitude,
            output_filename=filename,
            step=step_counter
        )

        print(f"Step {step_counter:03d} | J(dBA): {J:.4f}")
        step_counter += 1
        return J

    except Exception as e:
        print(f"Step {step_counter:03d} Failed: {e}")
        return 1e6

# 必要に応じた最適化の実行設定
bounds = [(1.0, 5.0) for _ in range(4)]  # 例として微調整用変数の境界
res = differential_evolution(
    objective,
    bounds=bounds,
    strategy='best1bin',
    maxiter=30,
    popsize=10,
    seed=42,
    disp=True
)
