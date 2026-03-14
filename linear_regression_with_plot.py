import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors

def compute_error_for_line_given_points(b, m, points):
    total_error = 0
    for p in points:
        x = p[0]
        y = p[1]
        total_error += (y - (m*x + b))**2   #finding sum of errors
    return total_error / len(points)

def step_gradient(b_current, m_current, points, learning_rate):
    b_gradient = 0
    m_gradient = 0
    N = float(len(points))

    for i in range(len(points)):
        x = points[i, 0]
        y = points[i, 1]
        b_gradient += -(2/N) * (y - (m_current*x + b_current))
        m_gradient += -(2/N) * x * (y - (m_current*x + b_current))

    new_b = b_current - learning_rate * b_gradient
    new_m = m_current - learning_rate * m_gradient
    return new_b, new_m

def gradient_descent_runner(points, initial_b, initial_m, learning_rate, num_iterations, history):
    b = initial_b
    m = initial_m
    points = np.array(points)

    for i in range(num_iterations):
        b, m = step_gradient(b, m, points, learning_rate)
        history.append((i, b, m))

    return b, m

def main():
    points = np.genfromtxt("data.csv", delimiter=",")

    learning_rate = 0.0001
    initial_b = 0.0
    initial_m = 0.0
    num_iterations = 1000
    history = []

    print("Starting: b = {0}, m = {1}, error = {2}".format(
        initial_b, initial_m, compute_error_for_line_given_points(initial_b, initial_m, points)
    ))

    b, m = gradient_descent_runner(points, initial_b, initial_m, learning_rate, num_iterations, history)

    print("Ending: b = {0}, m = {1}, error = {2}".format(
        b, m, compute_error_for_line_given_points(b, m, points)
    ))

    # --- Publication-grade 2D plot: data + initial guess + final fit + equation + MSE ---
    x = points[:, 0].astype(float)
    y = points[:, 1].astype(float)

    # Sort x so lines draw cleanly left->right
    idx = np.argsort(x)
    x_s = x[idx]
    y_s = y[idx]

    # If you want "initial line" to match your actual start, set these to your initial values
    b0, m0 = history[0][1], history[0][2]
    y0 = m0 * x_s + b0
    y_fit = m * x_s + b

    mse_final = np.mean((y - (m * x + b)) ** 2)
    ss_res = np.sum((y - (m * x + b)) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / ss_tot

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=160)

    ax.scatter(x, y, s=26, alpha=0.85, label="Data")
    ax.plot(x_s, y0, linewidth=2.0, label="Iteration 0")
    ax.plot(x_s, y_fit, linewidth=3.0, label="Final fit (GD)")

    ax.set_title("Linear Regression via Gradient Descent", pad=10)
    ax.set_xlabel("Hours Studied")
    ax.set_ylabel("Test Score")

    # Annotation box: equation + MSE
    eq = f"$\\hat{{y}} = {m:.3f}x + {b:.3f}$\nMSE = {mse_final:.2f}\n$R^2$ = {r2:.3f}"
    ax.text(
        0.02, 0.98, eq,
        transform=ax.transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="0.7")
    )

    ax.legend(frameon=True, loc="lower right")
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    plt.show()
    # --- end 2D plot ---

    x = points[:, 0].astype(float)
    y = points[:, 1].astype(float)

    def mse(b0, m0):
        y_hat = m0 * x + b0
        return np.mean((y - y_hat) ** 2)

    # Tight, sensible grid around the solution so the surface is readable
    m_vals = np.linspace(m - 0.8, m + 0.8, 160)
    b_vals = np.linspace(b - 18.0, b + 18.0, 160)
    M, B = np.meshgrid(m_vals, b_vals)

    Z = np.empty_like(M, dtype=float)
    for i in range(B.shape[0]):
        for j in range(B.shape[1]):
            Z[i, j] = mse(B[i, j], M[i, j])

    # Path (thin it so it doesn't clutter)
    b_path = np.array([h[1] for h in history], dtype=float)
    m_path = np.array([h[2] for h in history], dtype=float)

    step = max(1, len(history) // 250)  # ~250 points max on the path
    b_path = b_path[::step]
    m_path = m_path[::step]
    z_path = np.array([mse(bi, mi) for bi, mi in zip(b_path, m_path)], dtype=float)

    fig = plt.figure(figsize=(8.5, 6.2), dpi=160)
    ax = fig.add_subplot(111, projection="3d")

    # Cap colour scale to improve contrast (visual clarity > showing extreme edges)
    z_lo = float(np.min(Z))
    z_hi = float(np.percentile(Z, 92))  # tweak: 90–97
    norm = colors.Normalize(vmin=z_lo, vmax=z_hi)

    surf = ax.plot_surface(
        M, B, Z,
        cmap="plasma",
        norm=norm,
        edgecolor="none",
        antialiased=True,
        alpha=0.9
    )

    ax.plot(m_path, b_path, z_path, color="black", linewidth=3.2)

    ax.set_title("Convex Loss Surface $J(m,b)$ with Gradient Descent Trajectory", pad=12)
    ax.set_xlabel("Slope $m$")
    ax.set_ylabel("Intercept $b$")
    ax.set_zlabel("MSE $J(m,b)$")

    # Better camera + proportions
    ax.view_init(elev=16, azim=105)
    ax.set_box_aspect((1, 1, 0.6))

    cbar = fig.colorbar(surf, shrink=0.6, aspect=14, pad=0.08)
    cbar.set_label("MSE $J(m,b)$")

    fig.tight_layout()
    plt.show()
    # --- end 3D plot ---


if __name__ == "__main__":
    main()