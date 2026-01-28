import numpy as np
import matplotlib.pyplot as plt

from scipy.constants import k as k_b
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize

K1 = -0.8
K2 = -1.0
M_ABS = 1.0
H_ABS = 0.9
THETA_H = np.pi / 4
PHI_H = np.pi / 2

K_SPRING = 10.0

theta = np.linspace(0, np.pi, 300)
phi = np.linspace(0, 2 * np.pi, 300)
Theta, Phi = np.meshgrid(theta, phi)

Mx = M_ABS * np.sin(Theta) * np.cos(Phi)
My = M_ABS * np.sin(Theta) * np.sin(Phi)
Mz = M_ABS * np.cos(Theta)

Hx = H_ABS * np.sin(THETA_H) * np.cos(PHI_H)
Hy = H_ABS * np.sin(THETA_H) * np.sin(PHI_H)
Hz = H_ABS * np.cos(THETA_H)


def calculate_energy():
    return (
        K2 * Mx**2 - K1 * Mz**2 - (Hx * Mx + Hy * My + Hz * Mz)
    )


def calculate_energy_1(theta_val, phi_val):
    Mx = M_ABS * np.sin(theta_val) * np.cos(phi_val)
    My = M_ABS * np.sin(theta_val) * np.sin(phi_val)
    Mz = M_ABS * np.cos(theta_val)

    Hx = H_ABS * np.sin(THETA_H) * np.cos(PHI_H)
    Hy = H_ABS * np.sin(THETA_H) * np.sin(PHI_H)
    Hz = H_ABS * np.cos(THETA_H)

    return K2 * Mx**2 - K1 * Mz**2 - (Hx * Mx + Hy * My + Hz * Mz)


def calculate_gradient(theta_val, phi_val):
    eps = 1e-8

    E_current = calculate_energy_1(theta_val, phi_val)
    E_theta_plus = calculate_energy_1(theta_val + eps, phi_val)
    E_phi_plus = calculate_energy_1(theta_val, phi_val + eps)
    E_theta_minus = calculate_energy_1(theta_val - eps, phi_val)
    E_phi_minus = calculate_energy_1(theta_val, phi_val - eps)

    dE_dtheta = (E_theta_plus - E_theta_minus) / (2 * eps)
    dE_dphi = (E_phi_plus - E_phi_minus) / (2 * eps)

    return np.array([dE_dtheta, dE_dphi])


def calculate_partial_energy(theta_val, phi_val):
    sin_theta = np.sin(theta_val)
    cos_theta = np.cos(theta_val)
    sin_theta_2 = np.sin(2 * theta_val)

    sin_phi = np.sin(phi_val)
    cos_phi = np.cos(phi_val)
    sin_phi_2 = np.sin(2 * phi_val)

    dE_dtheta = (
        K2 * (cos_phi)**2 * sin_theta_2 + K1 * sin_theta_2
        - Hx * cos_theta * cos_phi - Hy * cos_theta * sin_phi + Hz * sin_theta
    )

    dE_dphi = (
        -K2 * sin_theta**2 * sin_phi_2 -
        Hx * sin_theta * sin_phi - Hy * sin_theta * cos_phi
    )
    return dE_dtheta, dE_dphi


def calculate_hessian(theta_val, phi_val):
    sin_theta = np.sin(theta_val)
    cos_theta = np.cos(theta_val)
    sin_2theta = np.sin(2 * theta_val)
    cos_2theta = np.cos(2 * theta_val)

    sin_phi = np.sin(phi_val)
    cos_phi = np.cos(phi_val)
    cos_2phi = np.cos(2 * phi_val)

    d2E_dtheta2 = (
        2 * K2 * (cos_phi**2) * cos_2theta
        + 2 * K1 * cos_2theta
        + Hx * sin_theta * cos_phi
        + Hy * sin_theta * sin_phi
        + Hz * cos_theta
    )

    d2E_dphi2 = (
        -2 * K2 * sin_theta**2 * cos_2phi
        - Hx * sin_theta * cos_phi
        + Hy * sin_theta * sin_phi
    )

    d2E_dtheta_dphi = (
        -2 * K2 * sin_2theta * sin_phi * cos_phi
        + Hx * cos_theta * sin_phi
        - Hy * cos_theta * cos_phi
    )

    hessian = np.array([
        [d2E_dtheta2, d2E_dtheta_dphi],
        [d2E_dtheta_dphi, d2E_dphi2]
    ])

    return hessian


def calculate_hessian_numerical(theta_val, phi_val, eps=1e-6):
    def grad_numerical(theta, phi):
        dE_dtheta = (calculate_energy_1(theta + eps, phi)
                     - calculate_energy_1(theta - eps, phi)) / (2 * eps)
        dE_dphi = (calculate_energy_1(theta, phi + eps)
                   - calculate_energy_1(theta, phi - eps)) / (2 * eps)
        return np.array([dE_dtheta, dE_dphi])

    d2E_dtheta2 = (calculate_energy_1(theta_val + eps, phi_val)
                   - 2 * calculate_energy_1(theta_val, phi_val)
                   + calculate_energy_1(theta_val - eps, phi_val)) / (eps**2)

    d2E_dphi2 = (calculate_energy_1(theta_val, phi_val + eps)
                 - 2 * calculate_energy_1(theta_val, phi_val)
                 + calculate_energy_1(theta_val, phi_val - eps)) / (eps**2)

    d2E_dtheta_dphi = (calculate_energy_1(theta_val + eps, phi_val + eps)
                       - calculate_energy_1(theta_val + eps, phi_val - eps)
                       - calculate_energy_1(theta_val - eps, phi_val + eps)
                       + calculate_energy_1(theta_val - eps, phi_val - eps)) / (4 * eps**2)

    hessian_numerical = np.array([
        [d2E_dtheta2, d2E_dtheta_dphi],
        [d2E_dtheta_dphi, d2E_dphi2]
    ])

    return hessian_numerical


E = calculate_energy()

local_min = (E == minimum_filter(E, size=10))
min_coords_initial = np.column_stack((Theta[local_min], Phi[local_min]))
min_energies_initial = E[local_min]

theta_threshold = 0.01
valid_mask = ((min_coords_initial[:, 0] > theta_threshold)
              & (min_coords_initial[:, 0] < np.pi - theta_threshold))
min_coords_initial = min_coords_initial[valid_mask]
min_energies_initial = min_energies_initial[valid_mask]


def energy_func(params):
    theta_val, phi_val = params
    return calculate_energy_1(theta_val, phi_val)


def gradient_func(params):
    theta_val, phi_val = params
    dE_dtheta, dE_dphi = calculate_partial_energy(theta_val, phi_val)
    return np.array([dE_dtheta, dE_dphi])


refined_minima = []
refined_energies = []

print("Уточнение минимумов с помощью численной оптимизации:")

for i, (init_coord, init_energy) in enumerate(zip(min_coords_initial, min_energies_initial)):
    bounds = [(0, np.pi), (0, 2 * np.pi)]

    result = minimize(energy_func, init_coord, method='L-BFGS-B',
                      bounds=bounds, jac=gradient_func,
                      options={'gtol': 1e-10, 'ftol': 1e-12})

    if result.success:
        theta_opt = result.x[0] % np.pi
        phi_opt = result.x[1] % (2 * np.pi)
        energy_opt = result.fun

        is_duplicate = False
        for existing_coord in refined_minima:
            theta_diff = abs(existing_coord[0] - theta_opt)
            phi_diff = abs((existing_coord[1] - phi_opt + np.pi)
                           % (2 * np.pi) - np.pi)

            if theta_diff < 0.01 and phi_diff < 0.01:
                is_duplicate = True
                break

        if not is_duplicate:
            refined_minima.append([theta_opt, phi_opt])
            refined_energies.append(energy_opt)

            grad = gradient_func([theta_opt, phi_opt])
            grad_norm = np.linalg.norm(grad)

            print(f"  Минимум {len(refined_minima)}:")
            print(f"    theta = {theta_opt:.8f}, phi = {phi_opt:.8f}, E = {energy_opt:.8f}")
            print(f"    dE/dtheta = {grad[0]:.12f}, dE/dphi = {grad[1]:.12f}")

min_coords = np.array(refined_minima)
min_energies = np.array(refined_energies)

sorted_indices = np.argsort(min_energies)
min_coords = min_coords[sorted_indices]
min_energies = min_energies[sorted_indices]


if len(min_coords) >= 2:
    start_min = min_coords[0]
    end_min = min_coords[1]
    print(f"\nДва минимума с наименьшей энергией:")
    print(f"  Минимум 1: theta = {start_min[0]:.8f}, phi = {start_min[1]:.8f}, E = {min_energies[0]:.8f}")
    print(f"  Минимум 2: theta = {end_min[0]:.8f}, phi = {end_min[1]:.8f}, E = {min_energies[1]:.8f}")
# else:
#     start_min = min_coords[0]
#     phi_sym = (start_min[1] + np.pi) % (2 * np.pi)
#     end_min = np.array([start_min[0], phi_sym])

#     energy_sym = calculate_energy_1(end_min[0], end_min[1])

#     print(f"\nНайден только один минимум, создаем симметричный:")
#     print(f"  Минимум 1: theta = {start_min[0]:.8f}, phi = {start_min[1]:.8f}, E = {min_energies[0]:.8f}")
#     print(f"  Минимум 2 (симметричный): theta = {end_min[0]:.8f}, phi = {end_min[1]:.8f}, E = {energy_sym:.8f}")

#     min_coords = np.vstack([min_coords, end_min])
#     min_energies = np.append(min_energies, energy_sym)


print("ПРОИЗВОДНАЯ В МИНИМУМАХ:")

minima_to_check = [(start_min, min_energies[0])]
if len(min_coords) > 1:
    minima_to_check.append((end_min, min_energies[1]))
else:
    energy_sym = calculate_energy_1(end_min[0], end_min[1])
    minima_to_check.append((end_min, energy_sym))

for i, (coord, energy) in enumerate(minima_to_check):
    theta_val, phi_val = coord
    dE_dtheta, dE_dphi = calculate_partial_energy(theta_val, phi_val)
    grad_norm = np.sqrt(dE_dtheta**2 + dE_dphi**2)

    print(f"\nМинимум {i + 1}: theta = {theta_val:.6f}, phi = {phi_val:.6f}, E = {energy:.6f}")
    print(f"  dE/dtheta = {dE_dtheta:.10f}")
    print(f"  dE/dphi = {dE_dphi:.10f}")
    print(f"  Норма градиента = {grad_norm:.10f}")

print("АНАЛИЗ ГЕССИАНА В МИНИМУМАХ:")

for i, (coord, energy) in enumerate(
    [(start_min, min_energies[0]), (end_min, min_energies[1])]
):
    theta_val, phi_val = coord

    print(
        f"\nМинимум {i + 1}: theta = {theta_val:.8f}, phi = {phi_val:.8f}, E = {energy:.8f}"
    )

    hessian_analytical = calculate_hessian(theta_val, phi_val)
    hessian_numerical = calculate_hessian_numerical(theta_val, phi_val)

    print("\nАналитический гессиан:")
    print(f"  d^2E/dtheta^2 = {hessian_analytical[0, 0]:.12f}")
    print(f"  d^2E/dphi^2 = {hessian_analytical[1, 1]:.12f}")
    print(f"  d^2E/dtheta dphi = d^2E/dphi dtheta = {hessian_analytical[0, 1]:.12f}")

    print("\nЧисленный гессиан:")
    print(f"  d^2E/dtheta^2 = {hessian_numerical[0, 0]:.12f}")
    print(f"  d^2E/dphi^2 = {hessian_numerical[1, 1]:.12f}")
    print(f"  d^2E/dtheta dphi = d^2E/dphi dtheta = {hessian_numerical[0, 1]:.12f}")

    diff = np.abs(hessian_analytical - hessian_numerical)
    max_diff = np.max(diff)

    if max_diff < 1e-6:
        print(f"\nАналитический и численный гессианы совпадают с точностью {max_diff:.2e}")

    eigenvalues = np.linalg.eigvals(hessian_analytical)
    print(f"  Собственные значения гессиана: lambda_1 = {eigenvalues[0]:.12f}, lambda_2 = {eigenvalues[1]:.12f}")

    det_hessian = np.linalg.det(hessian_analytical)
    trace_hessian = np.trace(hessian_analytical)
    print(f"det(H) = {det_hessian:.12f}")
    print(f"Tr(H) = {trace_hessian:.12f}")

    if np.all(eigenvalues > 0):
        print("ЛОКАЛЬНЫЙ МИНИМУМ")
    elif np.all(eigenvalues < 0):
        print("ЛОКАЛЬНЫЙ МАКСИМУМ")
    elif eigenvalues[0] * eigenvalues[1] < 0:
        print("СЕДЛОВАЯ ТОЧКА")

N = int(input("\nВведите число разбиений N для упругой ленты: "))


def generate_points_along_line(start, end, n_points):
    theta_points = start[0] + (end[0] - start[0]) * np.arange(n_points) / (n_points - 1)
    phi_points = start[1] + (end[1] - start[1]) * np.arange(n_points) / (n_points - 1)
    phi_points = np.mod(phi_points, 2 * np.pi)

    return theta_points, phi_points


def calculate_tangent_vectors(theta_points, phi_points):
    n_points = len(theta_points)
    tau_theta = np.zeros(n_points)
    tau_phi = np.zeros(n_points)

    for i in range(n_points):
        if i == 0:
            d_theta = theta_points[1] - theta_points[0]
            d_phi = phi_points[1] - phi_points[0]
        elif i == n_points - 1:
            d_theta = theta_points[n_points - 1] - theta_points[n_points - 2]
            d_phi = phi_points[n_points - 1] - phi_points[n_points - 2]
        else:
            d_theta = theta_points[i + 1] - theta_points[i - 1]
            d_phi = phi_points[i + 1] - phi_points[i - 1]

        if d_phi > np.pi:
            d_phi -= 2 * np.pi
        elif d_phi < -np.pi:
            d_phi += 2 * np.pi

        norm = np.sqrt(d_theta**2 + d_phi**2)

        if norm > 1e-10:
            tau_theta[i] = d_theta / norm
            tau_phi[i] = d_phi / norm
        else:
            tau_theta[i] = 0
            tau_phi[i] = 0

    return tau_theta, tau_phi


def calculate_spring_force(theta_points, phi_points, k_spring):
    n_points = len(theta_points)
    F_spring_theta = np.zeros(n_points)
    F_spring_phi = np.zeros(n_points)

    for i in range(n_points):
        if i == 0:
            d_theta = theta_points[1] - theta_points[0]
            d_phi = phi_points[1] - phi_points[0]
            F_spring_theta[i] = k_spring * d_theta
            F_spring_phi[i] = k_spring * d_phi
        elif i == n_points - 1:
            d_theta = theta_points[n_points - 1] - theta_points[n_points - 2]
            d_phi = phi_points[n_points - 1] - phi_points[n_points - 2]
            F_spring_theta[i] = -k_spring * d_theta
            F_spring_phi[i] = -k_spring * d_phi
        else:
            d_theta_prev = theta_points[i] - theta_points[i - 1]
            d_phi_prev = phi_points[i] - phi_points[i - 1]
            d_theta_next = theta_points[i + 1] - theta_points[i]
            d_phi_next = phi_points[i + 1] - phi_points[i]

            F_spring_theta[i] = k_spring * (d_theta_next - d_theta_prev)
            F_spring_phi[i] = k_spring * (d_phi_next - d_phi_prev)

    return F_spring_theta, F_spring_phi


def nudged_elastic_band(start_min, end_min, n_points, k_spring, max_iter=10000, tol=1e-6):
    theta_points, phi_points = generate_points_along_line(start_min, end_min, n_points)

    theta_points[0] = start_min[0]
    phi_points[0] = start_min[1]
    theta_points[-1] = end_min[0]
    phi_points[-1] = end_min[1]

    learning_rate = 0.001

    num_curves = 10
    intermediate_paths = []
    iterations_list = []

    intermediate_paths.append((theta_points.copy(), phi_points.copy()))
    iterations_list.append(0)

    save_step = max(1, max_iter // (num_curves - 1))

    final_iteration = max_iter

    prev_F_parallel_norm = None
    prev_F_total_norm = None

    for iteration in range(max_iter):
        tau_theta, tau_phi = calculate_tangent_vectors(theta_points, phi_points)
        F_spring_theta, F_spring_phi = calculate_spring_force(theta_points, phi_points, k_spring)

        F_perp_norm = np.zeros(n_points)
        F_parallel_norm = np.zeros(n_points)
        F_total_norm = np.zeros(n_points)

        for i in range(1, n_points - 1):
            grad_E = calculate_gradient(theta_points[i], phi_points[i])
            F_energy = -grad_E

            F_total = np.array([F_energy[0] + F_spring_theta[i],
                                F_energy[1] + F_spring_phi[i]])

            tau = np.array([tau_theta[i], tau_phi[i]])

            F_parallel = np.dot(F_total, tau) * tau
            F_perp = -grad_E - np.dot(-grad_E, tau) * tau

            F_perp_norm[i] = np.linalg.norm(F_perp)
            F_parallel_norm[i] = np.linalg.norm(F_parallel)
            F_total_norm[i] = np.linalg.norm(F_total)

            theta_shift = learning_rate * F_perp[0]
            phi_shift = learning_rate * F_perp[1]

            if abs(theta_shift) > 0.1:
                theta_shift = 0.1 * np.sign(theta_shift)
            if abs(phi_shift) > 0.1:
                phi_shift = 0.1 * np.sign(phi_shift)

            theta_points[i] += theta_shift
            phi_points[i] += phi_shift

            theta_points[i] = np.clip(theta_points[i], 0, np.pi)
            phi_points[i] = np.mod(phi_points[i], 2 * np.pi)

        max_F_perp = np.max(F_perp_norm[1:-1])
        max_F_parallel = np.max(F_parallel_norm[1:-1])
        max_F_total = np.max(F_total_norm[1:-1])

        current_iteration = iteration + 1

        for curve_num in range(2, num_curves + 1):
            target_iteration = (curve_num - 1) * save_step
            if (current_iteration == target_iteration
                    or (current_iteration > target_iteration
                        and len(intermediate_paths) < curve_num)):
                if len(intermediate_paths) < num_curves:
                    intermediate_paths.append((theta_points.copy(), phi_points.copy()))
                    iterations_list.append(current_iteration)

    if len(intermediate_paths) < num_curves:
        if len(intermediate_paths) > 0:
            intermediate_paths[-1] = (theta_points.copy(), phi_points.copy())
            iterations_list[-1] = final_iteration + 1
        else:
            intermediate_paths.append((theta_points.copy(), phi_points.copy()))
            iterations_list.append(final_iteration + 1)

    while len(intermediate_paths) < num_curves:
        intermediate_paths.append(intermediate_paths[-1])
        iterations_list.append(iterations_list[-1])

    return theta_points, phi_points, intermediate_paths, iterations_list


plt.figure(figsize=(14, 10))

theta_min_zoom = min(start_min[0], end_min[0]) - 0.2
theta_max_zoom = max(start_min[0], end_min[0]) + 0.2
phi_min_zoom = min(start_min[1], end_min[1]) - 0.5
phi_max_zoom = max(start_min[1], end_min[1]) + 0.5

phi_min_zoom = max(phi_min_zoom, 0)
phi_max_zoom = min(phi_max_zoom, 2 * np.pi)

theta_min_zoom = max(theta_min_zoom, 0)
theta_max_zoom = min(theta_max_zoom, np.pi)

theta_mask = (theta >= theta_min_zoom) & (theta <= theta_max_zoom)
phi_mask = (phi >= phi_min_zoom) & (phi <= phi_max_zoom)

Theta_zoom = Theta[phi_mask, :][:, theta_mask]
Phi_zoom = Phi[phi_mask, :][:, theta_mask]
E_zoom = E[phi_mask, :][:, theta_mask]

contour = plt.contourf(Theta_zoom, Phi_zoom, E_zoom, levels=100, cmap='inferno')
plt.colorbar(contour, label='Энергия E', shrink=0.8)

plt.xlim(theta_min_zoom, theta_max_zoom)
plt.ylim(phi_min_zoom, phi_max_zoom)

plt.scatter(start_min[0], start_min[1], color='cyan', s=200,
            edgecolor='black', linewidth=2, label='Минимум 1', zorder=5)
plt.scatter(end_min[0], end_min[1], color='cyan', s=200,
            edgecolor='black', linewidth=2, label='Минимум 2', zorder=5)

theta_band, phi_band, intermediate_paths, iterations_list = nudged_elastic_band(
    start_min, end_min, N, K_SPRING, max_iter=10000)

colors = plt.cm.viridis(np.linspace(0, 1, len(intermediate_paths)))

for i, (theta_int, phi_int) in enumerate(intermediate_paths):
    iter_num = iterations_list[i]
    energy_int = calculate_energy_1(theta_int, phi_int)

    in_zoom_mask = ((theta_int >= theta_min_zoom) & (theta_int <= theta_max_zoom)
                    & (phi_int >= phi_min_zoom) & (phi_int <= phi_max_zoom))

    if np.any(in_zoom_mask):
        theta_in_zoom = theta_int[in_zoom_mask]
        phi_in_zoom = phi_int[in_zoom_mask]
        energy_in_zoom = energy_int[in_zoom_mask]

        if i == 0:
            label_line = f'Кривая 1: {iter_num} итераций (начальная)'
            line_style = '--'
            line_width = 2
            alpha = 0.8
        elif i == len(intermediate_paths) - 1:
            label_line = f'Кривая 10: {iter_num} итераций (финальная)'
            line_style = '-'
            line_width = 3
            alpha = 1.0
        else:
            label_line = f'Кривая {i + 1}: {iter_num} итераций'
            line_style = '-'
            line_width = 2
            alpha = 0.7 + 0.3 * (i / len(intermediate_paths))

        plt.plot(theta_in_zoom, phi_in_zoom, line_style, color=colors[i],
                 linewidth=line_width, alpha=alpha, label=label_line)

        point_size = 30 + 20 * (i / len(intermediate_paths))
        point_alpha = 0.5 + 0.5 * (i / len(intermediate_paths))

        plt.scatter(theta_in_zoom, phi_in_zoom, c=energy_in_zoom, cmap='plasma',
                    s=point_size, alpha=point_alpha, edgecolors='white',
                    linewidth=0.3, zorder=4)

energy_band = calculate_energy_1(theta_band, phi_band)
if len(energy_band) > 2:
    saddle_idx = np.argmax(energy_band[1:-1]) + 1
    saddle_theta = theta_band[saddle_idx]
    saddle_phi = phi_band[saddle_idx]

    if (saddle_theta >= theta_min_zoom and saddle_theta <= theta_max_zoom
            and saddle_phi >= phi_min_zoom and saddle_phi <= phi_max_zoom):

        plt.scatter(saddle_theta, saddle_phi,
                    color='green', s=250, marker='*', edgecolor='white', linewidth=2, zorder=6,
                    label=f'Седловая точка (E={energy_band[saddle_idx]:.3f})')

print("\n" + "=" * 60)
print("АНАЛИЗ ГЕССИАНА В СЕДЛОВОЙ ТОЧКЕ:")
print("=" * 60)

if len(energy_band) > 2:
    saddle_idx = np.argmax(energy_band[1:-1]) + 1
    saddle_theta = theta_band[saddle_idx]
    saddle_phi = phi_band[saddle_idx]
    saddle_energy = energy_band[saddle_idx]

    print(f"Седловая точка: theta = {saddle_theta:.8f}, phi = {saddle_phi:.8f}, E = {saddle_energy:.8f}")

    grad_saddle = gradient_func([saddle_theta, saddle_phi])
    grad_norm_saddle = np.linalg.norm(grad_saddle)

    hessian_saddle = calculate_hessian(saddle_theta, saddle_phi)
    eigenvalues_saddle = np.linalg.eigvals(hessian_saddle)
    det_hessian_saddle = np.linalg.det(hessian_saddle)

    print("\nГессиан в седловой точке:")
    print(f"  d^2E/dtheta^2 = {hessian_saddle[0, 0]:.12f}")
    print(f"  d^2E/dphi^2 = {hessian_saddle[1, 1]:.12f}")
    print(f"  d^2E/dtheta dphi = {hessian_saddle[0, 1]:.12f}")
    print(f"  Собственные значения: lambda_1 = {eigenvalues_saddle[0]:.12f}, "
          f"lambda_2 = {eigenvalues_saddle[1]:.12f}")
    print(f"det(H) = {det_hessian_saddle:.12f}")

    if eigenvalues_saddle[0] * eigenvalues_saddle[1] < 0:
        print(f"СЕДЛОВАЯ ТОЧКА")


def calculate_lifetime_full(
        E_min, E_saddle, theta_min, phi_min, theta_sp, phi_sp, T=300.0
):
    print("\n" + "=" * 60)
    print("РАСЧЕТ ВРЕМЕНИ ЖИЗНИ")
    print("=" * 60)

    print("\n1. ГЕССИАН В МИНИМУМЕ:")
    H_min = calculate_hessian(theta_min, phi_min)
    print(f"   Гессиан:")
    print(f"   [ {H_min[0, 0]:.6f}  {H_min[0, 1]:.6f} ]")
    print(f"   [ {H_min[1, 0]:.6f}  {H_min[1, 1]:.6f} ]")

    eigvals_min, eigvecs_min_2d = np.linalg.eig(H_min)
    idx_min = eigvals_min.argsort()
    eigvals_min = eigvals_min[idx_min]
    eigvecs_min_2d = eigvecs_min_2d[:, idx_min]

    print("\n2. ГЕССИАН В СЕДЛОВОЙ ТОЧКЕ:")
    H_sp = calculate_hessian(theta_sp, phi_sp)
    print("   Гессиан:")
    print(f"   [ {H_sp[0, 0]:.6f}  {H_sp[0, 1]:.6f} ]")
    print(f"   [ {H_sp[1, 0]:.6f}  {H_sp[1, 1]:.6f} ]")

    eigvals_sp, eigvecs_sp_2d = np.linalg.eig(H_sp)
    idx_sp = eigvals_sp.argsort()
    eigvals_sp = eigvals_sp[idx_sp]
    eigvecs_sp_2d = eigvecs_sp_2d[:, idx_sp]

    unstable_idx = np.where(eigvals_sp < 0)[0]
    if len(unstable_idx) == 0:
        print("Нет отрицательных собственных значений")
        return np.nan, np.nan, np.nan, np.nan, np.nan

    unstable_idx = unstable_idx[0]

    def get_tangent_basis(theta, phi):
        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)

        dS_dtheta = np.array([
            cos_theta * cos_phi,
            cos_theta * sin_phi,
            -sin_theta
        ])

        dS_dphi = np.array([
            -sin_theta * sin_phi,
            sin_theta * cos_phi,
            0
        ])

        return dS_dtheta, dS_dphi

    dS_dtheta_sp, dS_dphi_sp = get_tangent_basis(theta_sp, phi_sp)

    eigvecs_sp_3d = []
    for i in range(2):
        vec_2d = eigvecs_sp_2d[:, i]
        vec_3d = vec_2d[0] * dS_dtheta_sp + vec_2d[1] * dS_dphi_sp
        eigvecs_sp_3d.append(vec_3d)

    eigvecs_sp_3d = np.array(eigvecs_sp_3d).T

    S_sp = np.array([
        np.sin(theta_sp) * np.cos(phi_sp),
        np.sin(theta_sp) * np.sin(phi_sp),
        np.cos(theta_sp)
    ])

    gamma = 1.76e8
    mu = 1.0
    a_coeffs = np.zeros(2)

    print(f"   gamma = {gamma:.2e} рад/(с·Т), mu = {mu:.1f}")

    for n in range(2):
        e_n_3d = eigvecs_sp_3d[:, n]
        e_unstable_3d = eigvecs_sp_3d[:, unstable_idx]

        S_cross_e_n = np.cross(S_sp, e_n_3d)
        dot_product = np.dot(e_unstable_3d, S_cross_e_n)

        a_coeffs[n] = (gamma * eigvals_sp[n] / mu) * dot_product
