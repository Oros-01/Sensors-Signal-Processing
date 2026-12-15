"""
Демо к защите курсовой: фильтр Калмана.

Часть A — фильтр из конспекта Тимофея (2 состояния: угол θ и смещение нуля гироскопа b).
Часть B — EKF из статьи NCLT (8 состояний), проверка размеров матриц и якобианов.

Запуск:  python3 kalman_demo.py      (нужен только numpy)
"""
import numpy as np

np.set_printoptions(precision=5, suppress=True, linewidth=140)

# =====================================================================
# ЧАСТЬ A. Фильтр из конспекта: x = [θ, b]^T, u = ω (показание гироскопа)
# =====================================================================

def kalman_angle_bias(omega, z, dt, Q, R, x0, P0, use_offdiag=True, log_first=0):
    """
    Один в один как в конспекте:
      1) x^- = F x + B u
      2) P^- = F P F^T + Q
      3) K   = P^- H^T (H P^- H^T + R)^-1
      4) x   = x^- + K (z - H x^-)
      5) P   = (I - K H) P^-
    use_offdiag=False обнуляет элемент -dt в F (эксперимент: что будет без связи угол<->bias).
    """
    F = np.array([[1.0, -dt if use_offdiag else 0.0],
                  [0.0, 1.0]])
    B = np.array([[dt], [0.0]])
    H = np.array([[1.0, 0.0]])
    I = np.eye(2)

    x, P = x0.copy(), P0.copy()
    xs, Ks = [], []
    for k in range(len(omega)):
        # 1) прогноз состояния (a priori)
        x_pred = F @ x + B * omega[k]
        # 2) прогноз неопределённости
        P_pred = F @ P @ F.T + Q
        # 3) коэффициент Калмана
        S = H @ P_pred @ H.T + R              # 1x1: неопределённость инновации
        K = P_pred @ H.T @ np.linalg.inv(S)   # 2x1
        # 4) коррекция (a posteriori)
        innov = z[k] - (H @ x_pred)[0, 0]
        x = x_pred + K * innov
        # 5) обновление P
        P = (I - K @ H) @ P_pred

        xs.append(x.ravel().copy())
        Ks.append(K.ravel().copy())
        if k < log_first:
            print(f"--- шаг {k+1} ---")
            print("P^- =\n", P_pred)
            print("S   =", S.ravel(), "(= P^-_θθ + R)")
            print("K   =", K.ravel(), "  (K_θ, K_b)")
            print("инновация z - Hx^- =", round(innov, 6))
            print("x   =", x.ravel(), "\nP   =\n", P)
    return np.array(xs), np.array(Ks), P


def part_a():
    print("=" * 70)
    print("ЧАСТЬ A: фильтр из конспекта (θ, b)")
    print("=" * 70)
    rng = np.random.default_rng(0)
    dt, T = 0.01, 60.0
    n = int(T / dt)
    t = np.arange(n) * dt

    # «Реальный мир»: объект качается, у гироскопа есть постоянное смещение
    theta_true = 0.5 * np.sin(2 * np.pi * 0.1 * t)           # рад
    omega_true = np.gradient(theta_true, dt)                 # рад/с
    b_true = 0.05                                            # рад/с ≈ 2.9 °/с — большой bias
    sigma_g = 0.01                                           # шум гироскопа, рад/с
    sigma_a = 0.05                                           # шум угла по акселерометру, рад

    omega_meas = omega_true + b_true + rng.normal(0, sigma_g, n)   # ω_k в конспекте
    z = theta_true + rng.normal(0, sigma_a, n)                     # угол, посчитанный по акселерометру

    # Шумовые матрицы
    q_theta = (sigma_g * dt) ** 2     # шум гироскопа, попавший в угол за один шаг
    q_bias = (1e-3) ** 2 * dt         # bias медленно «гуляет» (random walk)
    Q = np.diag([q_theta, q_bias])
    R = np.array([[sigma_a ** 2]])
    x0 = np.array([[0.0], [0.0]])     # про bias на старте ничего не знаем
    P0 = np.diag([1.0, 1.0])          # и не уверены ни в чём

    print("\nПервые 2 шага подробно (смотри, как P_θb появляется из нуля):\n")
    kalman_angle_bias(omega_meas[:2], z[:2], dt, Q, R, x0, P0, log_first=2)

    xs, Ks, P = kalman_angle_bias(omega_meas, z, dt, Q, R, x0, P0)

    # Сравнение: просто интегрировать гироскоп / верить акселерометру / фильтр
    theta_gyro = np.cumsum(omega_meas) * dt
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    print("\nRMS ошибки угла, рад (чем меньше, тем лучше):")
    print(f"  только гироскоп (интеграл):   {rms(theta_gyro - theta_true):.4f}   <- уплывает из-за bias")
    print(f"  только акселерометр:          {rms(z - theta_true):.4f}   <- шумит")
    print(f"  фильтр Калмана:               {rms(xs[:, 0] - theta_true):.4f}")
    print(f"\nbias: истинный {b_true}, оценка в конце {xs[-1, 1]:.4f}  (на 5-й секунде: {xs[500, 1]:.4f})")
    print("установившийся K =", Ks[-1], " (K_θ — доверие акселерометру, K_b — как сильно правим bias)")

    # Эксперимент: убрали связь угол<->bias в F
    xs2, _, _ = kalman_angle_bias(omega_meas, z, dt, Q, R, x0, P0, use_offdiag=False)
    print("\nЭксперимент: F = I (убрали -Δt). Тогда P_θb всегда 0 и K_b = 0:")
    print(f"  оценка bias в конце: {xs2[-1, 1]:.4f}  (осталась 0 — bias фильтр «не видит»)")
    print(f"  RMS угла: {rms(xs2[:, 0] - theta_true):.4f}  (хуже)")

    # Числовой пример, который можно повторить руками
    print("\nРучной пример (Δt=0.1, P=diag(0.01,0.04), Q=diag(0.0006,0.0001), R=0.01):")
    dt_ = 0.1
    F = np.array([[1, -dt_], [0, 1.0]])
    Pm = F @ np.diag([0.01, 0.04]) @ F.T + np.diag([0.0006, 0.0001])
    S = Pm[0, 0] + 0.01
    K = Pm[:, 0] / S
    print("  P^- =\n", Pm)
    print("  S =", S, "  K =", K)
    print("  P =\n", (np.eye(2) - np.outer(K, [1, 0])) @ Pm)


# =====================================================================
# ЧАСТЬ B. EKF из статьи NCLT: x = [x, y, φ, θ, ψ, p, q, r]^T (8x1)
#          u = [v_r, v_l, δψ]^T (3x1)
# =====================================================================
IX, IY, IPHI, ITH, IPSI, IP, IQ, IR = range(8)


def f_process(x, u, dt):
    """Нелинейная модель процесса, формулы (4), (7), (8) статьи.
    ВАЖНО: в статье в (8) написано cos(θ), sin(θ), но θ там — pitch. Курс движения — ψ (yaw),
    поэтому здесь используется ψ. (Очевидная опечатка статьи.)"""
    vr, vl, dpsi = u
    vc = 0.5 * (vr + vl)
    phi, th, psi = x[IPHI], x[ITH], x[IPSI]
    p, q, r = x[IP], x[IQ], x[IR]
    phi_dot = p + np.sin(phi) * np.tan(th) * q + np.cos(phi) * np.tan(th) * r
    th_dot = np.cos(phi) * q - np.sin(phi) * r
    out = x.copy()
    out[IX] = x[IX] + vc * np.cos(psi) * dt
    out[IY] = x[IY] + vc * np.sin(psi) * dt
    out[IPHI] = phi + phi_dot * dt
    out[ITH] = th + th_dot * dt
    out[IPSI] = psi + dpsi          # приращение курса берётся прямо с FOG
    return out                       # p, q, r — модель «постоянной скорости»


def jac_F(x, u, dt):
    """F = df/dx (8x8), выведено вручную."""
    vr, vl, _ = u
    vc = 0.5 * (vr + vl)
    phi, th, psi = x[IPHI], x[ITH], x[IPSI]
    p, q, r = x[IP], x[IQ], x[IR]
    F = np.eye(8)
    F[IX, IPSI] = -vc * np.sin(psi) * dt
    F[IY, IPSI] = vc * np.cos(psi) * dt
    F[IPHI, IPHI] = 1 + dt * (q * np.cos(phi) * np.tan(th) - r * np.sin(phi) * np.tan(th))
    F[IPHI, ITH] = dt * (q * np.sin(phi) + r * np.cos(phi)) / np.cos(th) ** 2
    F[IPHI, IP] = dt
    F[IPHI, IQ] = dt * np.sin(phi) * np.tan(th)
    F[IPHI, IR] = dt * np.cos(phi) * np.tan(th)
    F[ITH, IPHI] = dt * (-q * np.sin(phi) - r * np.cos(phi))
    F[ITH, IQ] = dt * np.cos(phi)
    F[ITH, IR] = -dt * np.sin(phi)
    return F


def jac_G(x, dt):
    """G = df/du (8x3)."""
    psi = x[IPSI]
    G = np.zeros((8, 3))
    G[IX, 0] = G[IX, 1] = 0.5 * np.cos(psi) * dt
    G[IY, 0] = G[IY, 1] = 0.5 * np.sin(psi) * dt
    G[IPSI, 2] = 1.0
    return G


def numeric_jac(fun, x, eps=1e-6):
    J = np.zeros((len(fun(x)), len(x)))
    for i in range(len(x)):
        d = np.zeros_like(x); d[i] = eps
        J[:, i] = (fun(x + d) - fun(x - d)) / (2 * eps)
    return J


def part_b():
    print("\n" + "=" * 70)
    print("ЧАСТЬ B: EKF из NCLT (8 состояний)")
    print("=" * 70)
    dt = 0.01
    x = np.array([0, 0, 0.05, -0.03, 0.7, 0.01, -0.02, 0.1])   # произвольная точка
    u = np.array([1.1, 0.9, 0.002])

    # 1) проверка якобианов численно
    F = jac_F(x, u, dt)
    F_num = numeric_jac(lambda s: f_process(s, u, dt), x)
    G = jac_G(x, dt)
    G_num = numeric_jac(lambda uu: f_process(x, uu, dt), u)
    print("max |F_аналит - F_числ| =", np.abs(F - F_num).max())
    print("max |G_аналит - G_числ| =", np.abs(G - G_num).max())
    print("размеры: F", F.shape, " G", G.shape)

    # 2) Q по формуле (9) статьи
    s_vr = s_vl = 0.05; s_dpsi = 0.002
    s_phi = s_th = 1e-3; s_p = s_q = s_r = 1e-2
    Q = G @ np.diag([s_vr**2, s_vl**2, s_dpsi**2]) @ G.T \
        + np.diag([0, 0, s_phi**2, s_th**2, 0, s_p**2, s_q**2, s_r**2])
    print("Q 8x8, симметрична:", np.allclose(Q, Q.T), "| Q[x,y] =", Q[IX, IY], "(≠0: шум v_r, v_l «сдвигает» x и y вместе)")

    # 3) матрицы измерений (10)
    H_phith = np.zeros((2, 8)); H_phith[0, IPHI] = 1; H_phith[1, ITH] = 1
    H_pqr = np.zeros((3, 8)); H_pqr[0, IP] = H_pqr[1, IQ] = H_pqr[2, IR] = 1
    R_phith = np.diag([0.01**2, 0.01**2])
    R_pqr = np.diag([0.02**2] * 3)
    print("H_φθ", H_phith.shape, " H_pqr", H_pqr.shape,
          " R_φθ", R_phith.shape, " R_pqr", R_pqr.shape)

    # 4) 60 секунд «жизни» фильтра: предсказание на каждом шаге, коррекция по IMU
    rng = np.random.default_rng(1)
    xh = np.zeros(8); P = np.diag([1e-4, 1e-4, 1e-2, 1e-2, 1e-4, 1e-2, 1e-2, 1e-2])
    for k in range(int(60 / dt)):
        u = np.array([1.0, 1.0, 0.0005])            # едем ~1 м/с, чуть поворачивая
        Fk, Gk = jac_F(xh, u, dt), jac_G(xh, dt)
        Qk = Gk @ np.diag([s_vr**2, s_vl**2, s_dpsi**2]) @ Gk.T \
             + np.diag([0, 0, s_phi**2, s_th**2, 0, s_p**2, s_q**2, s_r**2])
        xh = f_process(xh, u, dt)                   # шаг 1: прогноз состояния
        P = Fk @ P @ Fk.T + Qk                      # шаг 2: прогноз P
        for H, Rm, z in ((H_phith, R_phith, rng.normal(0, 0.01, 2)),
                         (H_pqr, R_pqr, rng.normal(0, 0.02, 3))):
            S = H @ P @ H.T + Rm                    # шаг 3: K
            K = P @ H.T @ np.linalg.inv(S)          #   K: 8x2 или 8x3
            xh = xh + K @ (z - H @ xh)              # шаг 4
            P = (np.eye(8) - K @ H) @ P             # шаг 5
    sd = np.sqrt(np.diag(P))
    print("\nСтандартные отклонения (sqrt диагонали P) через 60 с:")
    for name, v in zip(["x, м", "y, м", "φ, рад", "θ, рад", "ψ, рад", "p", "q", "r"], sd):
        print(f"  {name:7s} {v:.5f}")
    print("-> x, y, ψ растут: их НИКТО не измеряет (H их не содержит), только прогноз по колёсам/FOG.")
    print("-> φ, θ, p, q, r ограничены: IMU их постоянно поправляет.")
    print("Это и есть причина дрейфа одометрии в твоей курсовой.")


if __name__ == "__main__":
    part_a()
    part_b()