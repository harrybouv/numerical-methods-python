import numpy as np
import matplotlib.pyplot as plt


def load_points(path="data.csv") -> np.ndarray:
    pts = np.genfromtxt(path, delimiter=",")
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected CSV with 2 columns (x,y). Got shape {pts.shape}")
    if np.isnan(pts).any():
        raise ValueError("data.csv contains NaN values. Clean the file first.")
    return pts.astype(float)


def sse_from_params(m: float, b: float, x: np.ndarray, y: np.ndarray) -> float:
    r = y - (m * x + b)
    return float(np.sum(r * r))


def newton_closed_form(points: np.ndarray) -> tuple[tuple[float, float], np.ndarray]:
    """
    One Newton step on quadratic least squares = solves normal equations.
    Returns (m,b) and losses at iter 0 and iter 1, measured on RAW x.
    """
    x = points[:, 0]
    y = points[:, 1]

    # Start at (0,0) for comparison
    theta0 = np.array([0.0, 0.0])  # [m, b]
    L0 = sse_from_params(theta0[0], theta0[1], x, y)

    # Hessian (constant for linear least squares in m,b)
    n = len(x)
    sx = np.sum(x)
    sxx = np.sum(x * x)
    H = 2.0 * np.array([[sxx, sx],
                        [sx,  n]])

    # Gradient at theta0
    r0 = y - (theta0[0] * x + theta0[1])
    g = np.array([
        -2.0 * np.sum(x * r0),  # d/dm SSE
        -2.0 * np.sum(r0),      # d/db SSE
    ])

    delta = np.linalg.solve(H, g)
    theta1 = theta0 - delta

    L1 = sse_from_params(theta1[0], theta1[1], x, y)
    return (float(theta1[0]), float(theta1[1])), np.array([L0, L1], dtype=float)


def gd_with_standardised_x(points: np.ndarray, lr: float = 0.05, n_iter: int = 400) -> tuple[tuple[float, float], np.ndarray]:
    """
    Runs GD on STANDARDISED x to avoid blow-ups, but records SSE on RAW x each iteration
    (after converting parameters back), so it’s directly comparable with Newton.
    Returns final (m,b) in RAW space and array of raw-space losses.
    """
    x_raw = points[:, 0]
    y = points[:, 1]

    mu = float(np.mean(x_raw))
    sd = float(np.std(x_raw))
    if sd == 0.0:
        raise ValueError("All x values identical -> cannot fit slope.")

    x = (x_raw - mu) / sd  # standardised

    # Parameters in standardised-x space: y ≈ m_std * x_std + b_std
    m_std, b_std = 0.0, 0.0

    losses_raw = []

    for _ in range(n_iter):
        # Convert current (m_std,b_std) to RAW (m,b) for loss reporting
        m_raw = m_std / sd
        b_raw = b_std - (m_std * mu / sd)
        losses_raw.append(sse_from_params(m_raw, b_raw, x_raw, y))

        # GD step in standardised space
        r = y - (m_std * x + b_std)
        dm = -2.0 * np.sum(x * r)
        db = -2.0 * np.sum(r)
        m_std -= lr * dm
        b_std -= lr * db

        # Safety: stop if it somehow diverges (shouldn't with standardised x + lr ~ 0.01–0.1)
        if not np.isfinite(m_std) or not np.isfinite(b_std):
            raise FloatingPointError("GD diverged: parameters became non-finite. Reduce lr.")

    # final loss (raw space)
    m_raw = m_std / sd
    b_raw = b_std - (m_std * mu / sd)
    losses_raw.append(sse_from_params(m_raw, b_raw, x_raw, y))

    return (float(m_raw), float(b_raw)), np.array(losses_raw, dtype=float)


def plot_convergence(gd_losses: np.ndarray, newton_losses: np.ndarray) -> None:
    plt.figure(figsize=(7.2, 4.6))
    plt.plot(np.arange(len(gd_losses)), gd_losses, label="Gradient Descent (x standardised)")
    plt.plot([0, 1], newton_losses, marker="o", linewidth=2.0, label="Newton (1 step)")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("SSE (log scale)")
    plt.title("Convergence: Gradient Descent vs Newton (Least Squares)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    points = load_points("data.csv")

    # Print basic sanity info
    x = points[:, 0]
    print("x min/max:", float(x.min()), float(x.max()))
    print("x mean/std:", float(x.mean()), float(x.std()))
    print("n points:", len(points))

    # Run methods
    gd_theta, gd_losses = gd_with_standardised_x(points, lr=0.0001, n_iter=400)
    newton_theta, newton_losses = newton_closed_form(points)

    print("\nGD final (m,b):", gd_theta, "SSE:", gd_losses[-1])
    print("Newton (m,b):", newton_theta, "SSE:", newton_losses[-1])

    # Plot
    plot_convergence(gd_losses, newton_losses)


if __name__ == "__main__":
    main()