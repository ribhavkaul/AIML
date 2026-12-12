# CS 4100: Artificial Intelligence - Gradient Descent Project
# Ribhav Kaul
# NU ID: 002356343

from matplotlib.ticker import MultipleLocator
import numpy as np
import matplotlib.pyplot as plt

# Helper: Put major gridlines at fixed increments on both axes.
def apply_grid(ax, xstep=1, ystep=1):
    '''
    Sets the major-tick spacing (and therefore the gridline spacing) on both
    axes. Default is an increment of 1 on each axis. Passed larger steps for
    wide ranged plots (e.g. the cholesterol data) so the grid stays readable.
    '''
    ax.xaxis.set_major_locator(MultipleLocator(xstep))
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.grid(which='major')

# The two quadratic functions and their exact derivatives
def f1(x):
    return x**2

def deriv_f1(x):
    return 2*x

def f2(x):
    return x**2 - 2*x + 3

def deriv_f2(x):
    return 2*x - 2

# The more complex function f3 (has multiple local minima) and its derivative
def f3(x):
    return np.sin(x) + np.cos(np.sqrt(2) * x)

def deriv_f3(x):
    return np.cos(x) - np.sqrt(2) * np.sin(np.sqrt(2) * x)

# Core gradient descent algorithm
# Params:
def gradient_descent(deriv_f, x0, alpha, epsilon, iter_max=1000, fn=None, x_range=None, file_name = None):
    x = x0
    iter = 0
    diff = epsilon + 1
    file = None
    if (file_name is not None):
        file = open(file_name, "w")
    while diff >= epsilon and iter < iter_max:
        if (file is not None):
            file.write(str(iter) + "\t" + str(x) + "\n")
        x_new = x - alpha * deriv_f(x)
        diff = abs(x_new - x)
        x = x_new
        iter += 1

        # this is to visualize how the point is moving
        if fn is not None:
            plt.clf() # clear previous frame
            if x_range is None:
                x_vals = np.linspace(x0 - 5, x0 + 5, 100)
            else:
                x_vals = np.linspace(x_range[0], x_range[1], 100)
            plt.xlabel('x')
            plt.ylabel('f(x)')
            plt.title('Gradient Descent Convergence')
            plt.plot(x_vals, fn(x_vals))
            plt.plot(x, fn(x), 'ro', markersize=8)
            apply_grid(plt.gca())          # gridlines every 1 unit
            plt.pause(0.1)  # draw + 100 ms wait

    if fn is not None:
        plt.show()

    if file is not None:
        file.write(str(iter) + "\t" + str(x) + "\n")
        file.close()
    return x, iter


# Section 2: numerical derivative approximation
def approx_deriv(f, x, h=1e-5):
    '''
    Approximates f'(x) using the limit definition (f(x+h) - f(x)) / h
    for a small step h. Works for any function f.
    '''
    return (f(x + h) - f(x)) / h

# Gradient descent that uses the approximated derivative (Section 2)
def gradient_descent_approx(f, x0, alpha, epsilon, iter_max=1000):
    '''
    Same as gradient_descent, but estimates the derivative numerically with
    approx_deriv(f, x) instead of taking an exact derivative function.
    '''
    x = x0
    iter = 0
    diff = epsilon + 1
    while diff >= epsilon and iter < iter_max:
        x_new = x - alpha * approx_deriv(f, x)
        diff = abs(x_new - x)
        x = x_new
        iter += 1
    return x, iter

# Section 3: two-variable function, partial-derivative approximations,
#     and two-variable gradient descent
def f_2d(x, y):
    return x**2 + y**2

def approx_partial_x(f, x, y, h=1e-5):
    # partial derivative w.r.t. x: (f(x+h, y) - f(x, y)) / h
    return (f(x + h, y) - f(x, y)) / h

def approx_partial_y(f, x, y, h=1e-5):
    # partial derivative w.r.t. y: (f(x, y+h) - f(x, y)) / h
    return (f(x, y + h) - f(x, y)) / h

def gradient_descent_2d(f, x0, y0, alpha, epsilon, iter_max=1000):
    '''
    Gradient descent for a function of two variables f(x, y), using the
    approximated partial derivatives. Stops when BOTH x and y change by less
    than epsilon, or when iter_max is reached.
    '''
    x, y = x0, y0
    iter = 0
    diff = epsilon + 1
    while diff >= epsilon and iter < iter_max:
        gx = approx_partial_x(f, x, y)        # slope in the x direction
        gy = approx_partial_y(f, x, y)        # slope in the y direction
        x_new = x - alpha * gx
        y_new = y - alpha * gy
        diff = max(abs(x_new - x), abs(y_new - y))  # both must settle below epsilon
        x, y = x_new, y_new
        iter += 1
    return x, y, iter

# Section 5: general gradient descent for any number of parameters
def gradient_descent_nd(cost, params0, alpha, epsilon, iter_max=10000, h=1e-5):
    '''
    Gradient descent for a cost function of several parameters (a numpy array).
    Estimates each partial derivative numerically. Stops when the largest
    parameter step is below epsilon, or iter_max is reached.
    '''
    params = np.array(params0, dtype=float)
    iter = 0
    diff = epsilon + 1
    while diff >= epsilon and iter < iter_max:
        grad = np.zeros_like(params)
        base = cost(params)
        for i in range(len(params)):
            step = np.zeros_like(params)
            step[i] = h
            grad[i] = (cost(params + step) - base) / h   # numerical partial derivative
        new_params = params - alpha * grad
        diff = np.max(np.abs(new_params - params))
        params = new_params
        iter += 1
    return params, iter

def plot_3d(f, x_opt, y_opt, title):
    '''
    3D surface plot of f(x, y) with the minimum found marked as a red dot.
    '''
    X = np.linspace(x_opt - 5, x_opt + 5, 100)
    Y = np.linspace(y_opt - 5, y_opt + 5, 100)
    X, Y = np.meshgrid(X, Y)
    Z = f(X, Y)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.7)
    ax.scatter([x_opt], [y_opt], [f(x_opt, y_opt)], color='red', s=60, label='minimum')
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('f(x, y)')
    # gridlines every 1 unit on the x and y axes
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.legend()
    plt.show()

# Section 4: load the (x, y) blood-pressure data
def load_data(filename):
    '''
    Loads the (x, y) data from a file into two arrays.
    x = first column (total cholesterol), y = second column (diastolic BP).
    '''
    data = np.loadtxt(filename)
    return data[:, 0], data[:, 1]

# Section 4: cost function for a linear model y = a*x + b
def cost_g(a, b, x, y):
    '''
    Cost function g(a, b) = sum over all points of (a*x_i + b - y_i)^2.
    Measures how far the line y = a*x + b is from the data.
    '''
    return np.sum((a * x + b - y) ** 2)

# Plot a function with one or more optimal points marked
def plot_opt(f, x_opts, title, x_range=None):
    '''
    Plots f(x) and marks the optimum/optima found by gradient descent.
    x_opts can be a single value or a list of values.
    x_range sets the x-axis plotting window as (low, high).
    '''
    if np.isscalar(x_opts):      # allow a single optimum or a list
        x_opts = [x_opts]
    if x_range is None:
        x_vals = np.linspace(min(x_opts) - 5, max(x_opts) + 5, 400)
    else:
        x_vals = np.linspace(x_range[0], x_range[1], 1000)
    plt.figure()
    plt.plot(x_vals, f(x_vals), label='f(x)')
    plt.scatter(x_opts, [f(x) for x in x_opts], color='red', zorder=5, label='optimal')
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    apply_grid(plt.gca())            # gridlines every 1 unit
    plt.legend()
    plt.show()

# Plot f3 over [0, 10] to see its local minima
def plot_f3():
    x_vals = np.linspace(0, 10, 1000)
    plt.figure()
    plt.plot(x_vals, f3(x_vals), label='f3(x)')
    plt.title("f3(x) = sin(x) + cos(sqrt(2)*x)")
    plt.xlabel('x')
    plt.ylabel('f3(x)')
    apply_grid(plt.gca())            # gridlines every 1 unit
    plt.legend()
    plt.show()

# All tests live inside main()
def main():
    # ===== Part 1: test on both functions (x0=3, alpha=0.1, epsilon=0.001) =====
    x_opt1, it1 = gradient_descent(deriv_f1, 3, 0.1, 0.001)
    print("f1 optimum:", x_opt1, "in", it1, "iters")
    plot_opt(f1, x_opt1, "f1(x) = x^2")

    x_opt2, it2 = gradient_descent(deriv_f2, 3, 0.1, 0.001)
    print("f2 optimum:", x_opt2, "in", it2, "iters")
    plot_opt(f2, x_opt2, "f2(x) = x^2 - 2x + 3")
    # Part 1 results:
    # f1 minimum found at x ~ 0.0037 (true: 0), f2 at x ~ 1.0039 (true: 1).
    # Both match the exact minima, confirming the algorithm works.

    # ===== Part 2: vary x0 (alpha=0.1, epsilon=0.001 fixed) =====
    print("\n--- Part 2: varying x0 ---")
    for x0 in [3, -3]:
        opt_f1, _ = gradient_descent(deriv_f1, x0, 0.1, 0.001, file_name = "file-x0-" + str(x0) + ".tsv")
        opt_f2, _ = gradient_descent(deriv_f2, x0, 0.1, 0.001)
        print(f"x0={x0}: f1 -> {opt_f1:.4f}, f2 -> {opt_f2:.4f}")
    # Part 2 written answer:
    # Both x0=3 and x0=-3 converge to the same minimum (f1 -> 0, f2 -> 1).
    # Expected: f1 and f2 are convex parabolas with a single global minimum,
    # so gradient descent always moves downhill to that one bottom regardless
    # of which side it starts on. The starting point changes the path, not the
    # destination.

    # ===== Part 3: vary alpha (x0=3, epsilon=0.001 fixed) =====
    print("\n--- Part 3: varying alpha (on f1) ---")
    x_range = (-5, 5)

    #for alpha in [1, 0.001, 0.0001]:
    for alpha in [1, 0.8, 0.1, 0.001, 0.0001]:
        #if alpha >= 0.01 and alpha < 1:
        #    opt, iters = gradient_descent(deriv_f1, 3, alpha, 0.001, fn=f1, x_range=x_range)
        #else:
        opt, iters = gradient_descent(deriv_f1, 3, alpha, 0.001, file_name = "file-alpha-" + str(alpha) + ".tsv")
        print(f"alpha={alpha}: f1 -> {opt:.4f} in {iters} iters")

    # Part 3 written answer:
    # - alpha=1 (too large): update becomes x_new = x - 1*(2x) = -x, so x
    #   oscillates between 3 and -3 forever, never converges, hits iter_max=1000
    #   and returns ~3. The step overshoots the minimum.
    # - alpha=0.001 (too small): converges very slowly and stops prematurely
    #   near x=0.5 (~896 iters). The step shrinks below epsilon before x reaches
    #   the true minimum at 0, triggering a "false" convergence.
    # - alpha=0.0001 (way too small): the first step is already below epsilon
    #   (0.0002*3 = 0.0006 < 0.001), so it stops after 1 iteration at x ~ 3,
    #   making essentially no progress.
    # Conclusion: step size must be balanced. Too large -> diverges/oscillates;
    # too small -> stops prematurely or barely moves. alpha=0.1 worked well.

    # ===== Part 4: vary epsilon (x0=3, alpha=0.1 fixed) =====
    print("\n--- Part 4: varying epsilon (on f1) ---")
    for epsilon in [0.1, 0.01, 0.0001]:
        opt, iters = gradient_descent(deriv_f1, 3, 0.1, epsilon, file_name = "file-epsilon-" + str(epsilon) + ".tsv")
        print(f"epsilon={epsilon}: f1 -> {opt:.4f} in {iters} iters")
    # Part 4 written answer:
    # epsilon is the stopping tolerance, i.e. the precision knob.
    # - Larger epsilon (0.1) stops sooner, while steps are still fairly large,
    #   so it halts further from the true minimum (x ~ 0.32) in fewer iterations.
    # - Smaller epsilon (0.0001) forces it to keep going until steps are tiny,
    #   landing much closer to the true minimum (x ~ 0.0004) but taking more
    #   iterations.
    # So epsilon trades off accuracy against the number of iterations: smaller
    # epsilon = more accurate but slower, larger epsilon = faster but less accurate.

    # ===== Section 1.2, Part 1: plot f3 to see its local minima =====
    plot_f3()
    # Section 1.2 Part 1 answer: f3 has 2 local minima on [0, 10]
    # (valleys around x ~ 2.7 and x ~ 6.2).

    # ===== Section 1.2, Part 2: gradient descent on f3 from different x0 =====
    print("\n--- Section 1.2: gradient descent on f3 (alpha=0.1, epsilon=0.0001) ---")
    f3_starts = [1, 4, 5, 7]
    f3_opts = []
    for x0 in f3_starts:
        opt, iters = gradient_descent(deriv_f3, x0, 0.1, 0.0001)
        f3_opts.append(opt)
        print(f"x0={x0}: f3 min at x = {opt:.4f} (f3 = {f3(opt):.4f}) in {iters} iters")
    plot_opt(f3, f3_opts, "f3(x) with local minima from x0 = 1, 4, 5, 7", x_range=(0, 10))
    # Section 1.2 Part 2 written answer:
    # Different starting points converge to DIFFERENT local minima:
    # x0=1 and x0=4 fall into the first valley (x ~ 2.72), while x0=5 and x0=7
    # fall into the second, deeper valley (x ~ 6.12, the global minimum).
    # Gradient descent only moves downhill to the NEAREST local minimum, so
    # starting at x0=1 or 4 it gets stuck in the shallower minimum and never
    # finds the global one. For a non-convex function the result depends heavily
    # on the starting point -- unlike the convex parabolas in Section 1.1.

    # ===== Section 2, Part 1: check the derivative approximation against exact =====
    print("\n--- Section 2: derivative approximation check ---")
    for x in [-2, 0, 1, 3]:
        print(f"x={x}: f1' approx={approx_deriv(f1, x):.4f} exact={deriv_f1(x):.4f} | "
              f"f2' approx={approx_deriv(f2, x):.4f} exact={deriv_f2(x):.4f}")
    # Section 2 Part 1 answer: the approximated derivative matches the exact
    # derivative to ~4 decimal places for both f1 and f2, confirming that
    # (f(x+h)-f(x))/h is an accurate estimate of f'(x) for small h.

    # ===== Section 2, Part 2: gradient descent using approximated derivatives =====
    a_opt1, a_it1 = gradient_descent_approx(f1, 3, 0.1, 0.001)
    a_opt2, a_it2 = gradient_descent_approx(f2, 3, 0.1, 0.001)
    print(f"f1 (approx deriv) optimum: {a_opt1:.4f} in {a_it1} iters")
    print(f"f2 (approx deriv) optimum: {a_opt2:.4f} in {a_it2} iters")
    # Section 2 Part 2 answer: yes, the results are essentially identical to the
    # exact-derivative version (f1 -> ~0, f2 -> ~1 in a similar number of iters).
    # This confirms gradient descent works just as well with a numerically
    # approximated derivative, which matters when the exact derivative is hard
    # or impossible to compute.

    # ===== Section 3: gradient descent on a 2-variable function =====
    print("\n--- Section 3: gradient descent on f(x,y) = x^2 + y^2 ---")
    x3, y3, it3 = gradient_descent_2d(f_2d, 3, 3, 0.1, 0.001)
    print(f"minimum at (x, y) = ({x3:.4f}, {y3:.4f}) in {it3} iters")
    plot_3d(f_2d, x3, y3, "f(x, y) = x^2 + y^2 with minimum")
    # Section 3 note: extended the derivative approximation to partial derivatives
    # (one per variable) and applied the same gradient descent logic to each
    # coordinate. Starting from (3, 3), it converges to the minimum at (0, 0),
    # the bottom of the x^2 + y^2 bowl.

    # ===== Section 4, Part 1: load the blood-pressure data =====
    print("\n--- Section 4: linear model on blood-pressure data ---")
    x_data, y_data = load_data('data_chol_dias_pressure.txt')
    print(f"loaded {len(x_data)} patients")
    plt.figure()
    plt.scatter(x_data, y_data, label='patients')
    plt.title("Diastolic BP vs Total Cholesterol")
    plt.xlabel("Total Cholesterol")
    plt.ylabel("Diastolic BP")
    apply_grid(plt.gca(), xstep=25, ystep=5)   # wide range: coarser grid stays readable
    plt.legend()
    plt.show()

    # ===== Section 4, Parts 2-4: fit a line with gradient descent =====
    # (Part 5 hint applied) Standardize x and y so the cost surface is well-behaved.
    mx, sx = x_data.mean(), x_data.std()
    my, sy = y_data.mean(), y_data.std()
    x_s = (x_data - mx) / sx
    y_s = (y_data - my) / sy

    # Part 2: cost g(a, b), closed over the scaled data
    g_scaled = lambda a, b: cost_g(a, b, x_s, y_s)

    # Part 3: gradient descent to find the best (a, b) in scaled space
    a_s, b_s, it4 = gradient_descent_2d(g_scaled, 0, 0, 0.01, 1e-6)

    # convert the scaled (a_s, b_s) back to the original units
    a_star = a_s * sy / sx
    b_star = my - a_star * mx + sy * b_s
    print(f"best fit: a* = {a_star:.4f}, b* = {b_star:.4f} (in {it4} iters)")

    # Part 4: plot the fitted line over the data
    plt.figure()
    plt.scatter(x_data, y_data, label='patients')
    line_x = np.linspace(x_data.min(), x_data.max(), 100)
    plt.plot(line_x, a_star * line_x + b_star, color='red', label='fitted line')
    plt.title("Linear fit: Diastolic BP vs Total Cholesterol")
    plt.xlabel("Total Cholesterol")
    plt.ylabel("Diastolic BP")
    apply_grid(plt.gca(), xstep=25, ystep=5)   # wide range: coarser grid stays readable
    plt.legend()
    plt.show()
    # Part 4 answer: the line passes through the middle of the points, so the
    # linear model fits this roughly-linear data well.

    # Part 5 written answer:
    # No, it was NOT easy on the RAW data. Because x is ~100-300 and y is ~60-100,
    # the cost surface g(a,b) is extremely stretched (ill-conditioned): the gradient
    # in the 'a' direction is huge (it scales with x^2, ~tens of thousands) while
    # the 'b' direction is tiny, so any reasonable step size makes 'a' overshoot to
    # infinity while 'b' barely moves. Standardizing the data (subtract mean, divide
    # by std, so x and y are ~order 1) makes the cost surface round and well-behaved,
    # so gradient descent converges easily. We then convert the scaled (a, b) back to
    # the original units for the final line.

    # ===== Section 5, Parts 1-3: same linear model on NON-LINEAR data =====
    print("\n--- Section 5: linear model on non-linear data ---")
    x2, y2 = load_data('data_chol_dias_pressure_non_lin.txt')

    # fit the SAME linear model (standardize, GD, convert back)
    mx2, sx2 = x2.mean(), x2.std()
    my2, sy2 = y2.mean(), y2.std()
    x2_s = (x2 - mx2) / sx2
    y2_s = (y2 - my2) / sy2
    g2 = lambda a, b: cost_g(a, b, x2_s, y2_s)
    a2_s, b2_s, _ = gradient_descent_2d(g2, 0, 0, 0.01, 1e-6)
    a2 = a2_s * sy2 / sx2
    b2 = my2 - a2 * mx2 + sy2 * b2_s
    print(f"linear fit on non-linear data: a = {a2:.4f}, b = {b2:.4f}")

    plt.figure()
    plt.scatter(x2, y2, label='patients')
    lx = np.linspace(x2.min(), x2.max(), 100)
    plt.plot(lx, a2 * lx + b2, color='red', label='linear fit')
    plt.title("Linear fit on non-linear data")
    plt.xlabel("Total Cholesterol")
    plt.ylabel("Diastolic BP")
    apply_grid(plt.gca(), xstep=25, ystep=5)   # wide range: coarser grid stays readable
    plt.legend()
    plt.show()
    # Section 5 Parts 1-3 written answer:
    # The linear model fits this dataset much WORSE. The data is curved
    # (non-linear), so a straight line cannot follow its shape -- it sits above
    # the data in some regions and below it in others, leaving large residuals.
    # A line has only two degrees of freedom (slope and intercept), which is not
    # enough to bend with the data.

    # ===== Section 5, Part 4: a better (quadratic) model y = a*x^2 + b*x + c =====
    # The data curves upward, so we fit a quadratic instead of a line. We fit on
    # the standardized data (so x^2 stays a reasonable size), then map the fitted
    # curve back to the original units for plotting.
    def cost_quad(params):
        a, b, c = params
        return np.sum((a * x2_s**2 + b * x2_s + c - y2_s) ** 2)

    quad_params, itq = gradient_descent_nd(cost_quad, [0.0, 0.0, 0.0], 0.01, 1e-6)
    print(f"quadratic fit (scaled a,b,c) = {quad_params} in {itq} iters")

    # build the fitted curve in original units
    curve_x = np.linspace(x2.min(), x2.max(), 200)
    curve_xs = (curve_x - mx2) / sx2
    a_q, b_q, c_q = quad_params
    curve_y = (a_q * curve_xs**2 + b_q * curve_xs + c_q) * sy2 + my2

    plt.figure()
    plt.scatter(x2, y2, label='patients')
    plt.plot(curve_x, curve_y, color='green', label='quadratic fit')
    plt.title("Quadratic fit on non-linear data")
    plt.xlabel("Total Cholesterol")
    plt.ylabel("Diastolic BP")
    apply_grid(plt.gca(), xstep=25, ystep=5)   # wide range: coarser grid stays readable
    plt.legend()
    plt.show()
    # Section 5 Part 4 written answer:
    # A quadratic model f(x) = a*x^2 + b*x + c fits the curved data much better
    # than a straight line. The extra squared term gives the model the curvature
    # it needs to bend with the data, so the green curve follows the points
    # closely across the whole range instead of cutting straight through them.
    # I fit it with a general gradient-descent function (gradient_descent_nd) that
    # handles any number of parameters, using the same numerical-gradient idea as
    # before, on the standardized data for numerical stability.

if __name__ == '__main__':
    main()