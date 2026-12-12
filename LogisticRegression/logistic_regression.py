import numpy as np
import util


def sigmoid(z):
    """Compute the sigmoid function."""
    return 1 / (1 + np.exp(-z))


def calc_grad(X, Y, theta):
    """Compute the gradient of the log-likelihood with respect to theta."""
    m = X.shape[0]

    # 1. Compute the predictions using the sigmoid function: h(x) = g(X * theta)
    # X shape: (m, d), theta shape: (d,) -> predictions shape: (m,)
    predictions = sigmoid(np.dot(X, theta))

    # 2. Compute the error vector (actual labels - predicted probabilities)
    # This aligns with gradient ascent for maximizing log-likelihood
    errors = Y - predictions

    # 3. Calculate the average gradient across all m training examples
    # X.T shape: (d, m), errors shape: (m,) -> grad shape: (d,)
    grad = (1 / m) * np.dot(X.T, errors)

    return grad


def logistic_regression(X, Y):
    """Train a logistic regression model using gradient ascent."""
    # Initialize theta (weights) with zeros
    theta = np.zeros(X.shape[1])
    learning_rate = 0.1
    tol = 0.001
    i = 0

    # Calculate initial gradient
    grad = calc_grad(X, Y, theta)

    # Gradient ascent loop: we move in the direction of the gradient
    # to maximize the log-likelihood function
    while np.linalg.norm(grad) > tol:
        theta = theta + learning_rate * grad
        i += 1
        grad = calc_grad(X, Y, theta)

    print(f"Converged in {i} iterations.")

    return theta


def main():
    print('==== Training model on data set 1 ====')
    X1, Y1 = util.load_csv('dataset1.csv', add_intercept=True)
    theta = logistic_regression(X1, Y1)
    util.plot(X1, Y1, theta, 'output_plot.png')
    print("Final Theta:", theta)


if __name__ == "__main__":
    main()