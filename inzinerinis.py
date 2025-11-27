import math
import numpy as np
import matplotlib.pyplot as plt
import multiprocessing
import time

# Atstumų kaina tarp parduotuvių
def C(x1, y1, x2, y2):
    return math.exp(-0.1 * ((x1 - x2)**2 + (y1 - y2)**2))

# Vietos netinkamumo kaina
def Cp(x1, y1, boundary=10):
    if -boundary <= x1 <= boundary and -boundary <= y1 <= boundary:
        return 0
    x_r = np.clip(x1, -boundary, boundary)
    y_r = np.clip(y1, -boundary, boundary)
    return 0.5 * ((x1 - x_r)**2 + (y1 - y_r)**2)

# Tikslo funkcija
def objective_function(new_stores, existing_stores, boundary=10):
    total_cost = 0
    m = new_stores.shape[0]
    all_stores = np.vstack([existing_stores, new_stores])
    for i in range(m):
        new_idx = len(existing_stores) + i
        x1, y1 = new_stores[i]
        total_cost += Cp(x1, y1, boundary)
        for j in range(len(all_stores)):
            if j != new_idx:
                x2, y2 = all_stores[j]
                total_cost += C(x1, y1, x2, y2)
    return total_cost

def worker_gradient(args):
    idx, new_stores, existing_stores, boundary, epsilon, f0 = args 
    grad_row = np.zeros(2)
        
    for j in range(2): 
        new_stores_plus = new_stores.copy()
        new_stores_plus[idx, j] += epsilon
        f_plus = objective_function(new_stores_plus, existing_stores, boundary)
        grad_row[j] = (f_plus - f0) / epsilon
    return grad_row


def compute_gradient(pool, new_stores, existing_stores, boundary=10, epsilon=1e-5):
    f0 = objective_function(new_stores, existing_stores, boundary)
    
    tasks = [
        (i, new_stores, existing_stores, boundary, epsilon, f0) 
        for i in range(new_stores.shape[0])
    ]
    results = pool.map(worker_gradient, tasks)
    return np.array(results)

def gradient_descent(existing_stores, new_stores_initial, pool, learning_rate=0.01,
                     max_iter=1000, tol=1e-6, boundary=10):
    new_stores = new_stores_initial.copy()
    history = []
    start_time = time.time()
    for iteration in range(max_iter):
        cost = objective_function(new_stores, existing_stores, boundary)
        history.append(cost)
        
        grad = compute_gradient(pool, new_stores, existing_stores, boundary)  
        new_stores_new = new_stores - learning_rate * grad
        
        if np.linalg.norm(new_stores_new - new_stores) < tol:
            print(f"Konvergavo po {iteration + 1} iteracijų")
            new_stores = new_stores_new
            break
            
        new_stores = new_stores_new
        
        if (iteration + 1) % 100 == 0:
            print(f"Iteracija {iteration + 1}, Tikslo funkcija: {cost:.4f}")
    end_time = time.time()
    elapsed_time = end_time - start_time
    elapsed_time_ms = elapsed_time * 1000
    print(f"Skaičiavimas užtruko: {elapsed_time_ms:.3f} ms.")  
    print(f"Skaičiavimas užtruko: {elapsed_time:.3f} s.")   
    return new_stores, history, elapsed_time

def plot_results(existing_stores, new_stores_initial, new_stores_final, history):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].scatter(existing_stores[:, 0], existing_stores[:, 1], c='blue', marker='o', s=100, label='Esamos')
    axes[0].scatter(new_stores_initial[:, 0], new_stores_initial[:, 1], c='red', marker='x', s=100, label='Naujos (prad)')
    axes[0].set_title('Pradinė konfigūracija')
    axes[0].grid(True)

    axes[1].scatter(existing_stores[:, 0], existing_stores[:, 1], c='blue', marker='o', s=100, label='Esamos')
    axes[1].scatter(new_stores_final[:, 0], new_stores_final[:, 1], c='green', marker='x', s=100, label='Naujos (opt)')
    axes[1].set_title('Galutinė konfigūracija')
    axes[1].grid(True)

    axes[2].plot(history, 'b-', linewidth=2)
    axes[2].set_title('Tikslo funkcija')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    #  (n,m) n - esamos, m - naujos
    data_sets = [
        #(3, 3),
        #(7, 9), 
        #(15, 18),
        #(19, 20),
        #(22, 25),
        #(27, 29), 
        #(30, 30),
        #(32, 36),
    ]
    
    processes_list = [16] 
    SEED = 123   
    
    # Optimizavimo parametrai
    LEARNING_RATE = 0.05
    MAX_ITER = 800
    TOLERANCE = 1e-5
    BOUNDARY = 10

    for (n_esamos, m_naujos) in data_sets:
        print(f"========================================")
        print(f"Duomenys: Esamų = {n_esamos}, Naujų = {m_naujos}")
        print(f"========================================")

        np.random.seed(SEED)
        existing = np.random.uniform(-BOUNDARY, BOUNDARY, size=(n_esamos, 2))
        new_stores_initial = np.random.uniform(-BOUNDARY, BOUNDARY, size=(m_naujos, 2))

        for num_proc in processes_list:
            print(f"\n--- Vykdoma su {num_proc} procesais ---")
            
            times = []
            NUM_REPEATS = 3
            
            for i in range(NUM_REPEATS):
                print(f"  Bandymas {i + 1}/{NUM_REPEATS}")
                with multiprocessing.Pool(processes=num_proc) as pool:
                    new_stores_final, history, elapsed_time = gradient_descent(
                        existing, new_stores_initial,
                        pool=pool,
                        learning_rate=LEARNING_RATE,
                        max_iter=MAX_ITER,
                        tol=TOLERANCE,
                        boundary=BOUNDARY
                    )
                times.append(elapsed_time)

            avg_time = sum(times) / len(times)
            print(f"\nVidutinis laikas ({NUM_REPEATS} bandymai): {avg_time * 1000:.3f} ms")
            print(f"Iteracijų skaičius: {len(history)}")
            print(f"Galutinė tikslo funkcijos vertė: {history[-1]:.4f}")

        # plot_results(existing, new_stores_initial, new_stores_final, history)