import numpy as np
import matplotlib.pyplot as plt

points = np.genfromtxt('data.csv', delimiter=',')
b_initial = 0
m_initial = 0
learning_rate = [ 0.0001, 0.00001, 0.000001]
num_iterations = 100


def compute_error(b, m, points):
   error = 0
   for i in range(len(points)):
        x = points[i, 0]
        y = points[i, 1]
        error+=  (y - (m*x+b))**2
   return error/len(points)



def gradient_descent(points, b_initial, m_initial, lr, num_iterations):
    b_current = b_initial
    m_current = m_initial
    N = len(points)
    history = []
    num = []


    for i in range(num_iterations):
        gradient_m = 0
        gradient_b = 0
        error = compute_error(b_current, m_current, points)
        history.append(error)
        num.append(i)

        for n in range(N):
            x = points[n, 0]
            y = points[n, 1]
            r = y - (m_current * x + b_current)
            gradient_m += -2.0 / N * x * r
            gradient_b += -2.0 / N * r

        m_current = m_current - lr*gradient_m
        b_current = b_current - lr*gradient_b

    return b_current, m_current, num, history



def main():

    plt.figure()

    for lr in learning_rate:
        b, m, steps, history = gradient_descent(points, b_initial, m_initial, lr, num_iterations)
        plt.plot(steps, history, label=f"lr={lr:g}")

    b, m, _, _ = gradient_descent(points, b_initial, m_initial, 0.0001, num_iterations)
    error = compute_error(b, m, points)
    b = round(b, 4)
    m = round(m, 4)
    error = round(error, 4)
    print("Line of Best Fit: y = ", m, "x + ", b)
    print("Error in result:", error)

    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("MSE (log scale)")
    plt.title("Gradient Descent Convergence")
    plt.grid(True, which="both", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.legend()
    plt.show()



if __name__ == '__main__':
    main()
