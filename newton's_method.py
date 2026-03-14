import numpy as np
import matplotlib.pyplot as plt

points = np.genfromtxt("data.csv", delimiter=",")

def loss(m, b, points):
    L = 0.0
    for x, y in points:
        r = y - (m*x + b)
        L += r*r
    return L

def gradient(m, b, points):
    m_sum = 0.0
    b_sum = 0.0
    for x, y in points:
        r = y - (m*x + b)
        m_sum += x * r
        b_sum += r
    return np.array([-2*m_sum, -2*b_sum])

def hessian(x):
    sum_x_squared = np.sum(x**2)
    sum_x = np.sum(x)
    n = len(x)
    return 2 * np.array([[sum_x_squared, sum_x],
                         [sum_x, n]])

def main():
    theta = np.array([0.0, 0.0])

    x = points[:, 0]
    H = hessian(x)

    g = gradient(theta[0], theta[1], points)
    delta = np.linalg.solve(H, g)

    theta = theta - delta

    print("Updated theta (m, b):", theta)
    print("Loss after update:", loss(theta[0], theta[1], points))

    m, b = theta
    x = points[:, 0]
    y = points[:, 1]
    x_line = np.linspace(min(x), max(x), 100)
    y_line = m * x_line + b

    plt.scatter(x, y)
    plt.plot(x_line, y_line)
    plt.show()

if __name__ == "__main__":
    main()

