def objective(y_vars):
    global step_counter

    # 右側（x = 0.0 〜 12.0 の動く点 ＋ 固定点 (15.2, 2.0)）
    right_points = list(zip(params.x_coords, y_vars)) + [params.fixed_end_point]

    # 左側（x = 0.0 を除いて x の符号を反転し、逆順にする）
    left_points = [(-x, y) for x, y in reversed(right_points) if x != 0.0]

    # 全体の制御点列: (-15.2, 2.0), (-12, y4), ..., (0, y0), ..., (12, y4), (15.2, 2.0)
    control_points = left_points + right_points

    filename = os.path.join(params.output_dir, f"step_{step_counter:03d}.xdmf")

    try:
        # 1. メッシュ生成
        domain, cell_tags, facet_tags = lib.rho_fields_from_controls(
            control_points=control_points,
            freq=params.test_freqs[0],
            source_pos=params.source_pos,
        )

        # 2. ヘルムホルツ解析 ＆ XDMFファイル出力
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

        print(f"Step {step_counter:03d} | y: {np.round(y_vars, 2)} -> J(dBA): {J:.4f}")
        step_counter += 1
        return J

    except Exception as e:
        print(f"Step {step_counter:03d} Failed: {e}")
        return 1e6

# bounds は params.y_init の長さ（5個）だけ作る
bounds = [(2.0, 12.0) for _ in params.y_init]
res = differential_evolution(
    objective,
    bounds=bounds,
    strategy='best1bin',
    maxiter=50,
    popsize=15,
    mutation=(0.5, 1.0),
    recombination=0.7,
    seed=42,
    disp=True
)
