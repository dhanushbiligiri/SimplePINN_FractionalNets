import os
import numpy as np
from tqdm import tqdm
import mpmath
from mpmath import mp

############################################################################################################
## LOAD DATA ##
def load_poly(N, data_dir):
    x = y = half = integral = point25 = None

    x_path = os.path.join(data_dir, f'{N}/x_poly.npy')
    y_path = os.path.join(data_dir, f'{N}/y_poly.npy')
    half_path = os.path.join(data_dir, f'{N}/half_poly.npy')
    integral_path = os.path.join(data_dir, f'{N}/integral_poly.npy')
    point25_path = os.path.join(data_dir, f'{N}/point25_poly.npy')
    if os.path.exists(x_path):  
        x = np.load(x_path)
    else:
        print(f"{x_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(y_path):  
        y = np.load(y_path)
    else:
        print(f"{y_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(half_path):  
        half = np.load(half_path)
    else:
        print(f"{half_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(integral_path):  
        integral = np.load(integral_path)
    else:
        print(f"{integral_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(point25_path):  
        point25 = np.load(point25_path)
    else:
        print(f"{point25_path} doesnot exist. Please generate data before loading.")

    return x, y, half, integral, point25

def load_sin(N, data_dir):
    x = y = half = integral = point25 = None

    x_path = os.path.join(data_dir, f'{N}/x_sin.npy')
    y_path = os.path.join(data_dir, f'{N}/y_sin.npy')
    half_path = os.path.join(data_dir, f'{N}/half_sin.npy')
    integral_path = os.path.join(data_dir, f'{N}/integral_sin.npy')
    point25_path = os.path.join(data_dir, f'{N}/point25_sin.npy')
    if os.path.exists(x_path):  
        x = np.load(x_path)
    else:
        print(f"{x_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(y_path):  
        y = np.load(y_path)
    else:
        print(f"{y_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(half_path):  
        half = np.load(half_path)
    else:
        print(f"{half_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(integral_path):  
        integral = np.load(integral_path)
    else:
        print(f"{integral_path} doesnot exist. Please generate data before loading.")

    if os.path.exists(point25_path):  
        point25 = np.load(point25_path)
    else:
        print(f"{point25_path} doesnot exist. Please generate data before loading.")

    return x, y, half, integral, point25

############################################################################################################
## POLY X, Y, HALF, INTEGRAL ##
def poly_data_gen(t, N, data_dir):
    """Loads datasets if they exist; otherwise, creates and saves them."""
    x_path = os.path.join(data_dir, f'{N}/x_poly.npy')
    y_path = os.path.join(data_dir, f'{N}/y_poly.npy')
    half_path = os.path.join(data_dir, f'{N}/half_poly.npy')
    integral_path = os.path.join(data_dir, f'{N}/integral_poly.npy')
    point25_path = os.path.join(data_dir, f'{N}/point25_poly.npy')

    if os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(half_path) and os.path.exists(integral_path):
        # Load existing datasets
        print("Polynomial Datasets exist.")
        x = np.load(x_path)
        y = np.load(y_path)
        half = np.load(half_path)
        integral = np.load(integral_path)
        point25 = np.load(point25_path)

    else:
        # Create datasets if they don't exist
        if os.path.isdir(f"{data_dir}/{N}")==False:
            os.mkdir(f"{data_dir}/{N}")
        print("Creating new Polynomial datasets...")
        x, y, half, integral, point25 = create_poly_dataset(t, N)
        # Save datasets for future use
        np.save(x_path, x)
        np.save(y_path, y)
        np.save(half_path, half)
        np.save(integral_path, integral)
        np.save(point25_path, point25)
    
    return x, y, half, integral, point25

def create_poly_dataset(t, N):
    """Generates a dataset with N samples."""
    D_in = len(t)  # Input dimension based on length of time vector

    x = np.zeros((N, D_in))             # Derivatives (input)
    y = np.zeros((N, D_in))             # Derivatives (input)
    half = np.zeros((N, D_in))          # Half-derivatives (label for middle layer)
    integral = np.zeros((N, D_in))      # Integrals (label for final output)
    point25 = np.zeros((N, D_in))

    for i in tqdm(range(N)):
        x_sample, y_sample, half_sample, integral_sample, point25_sample = single_poly_function(t)
        x[i, :] = x_sample
        y[i, :] = y_sample
        half[i, :] = half_sample
        integral[i, :] = integral_sample
        point25[i, :] = point25_sample
    
    return x, y, half, integral, point25

def single_poly_function(t):    
    """Generates a polynomial, its derivative, half derivative, and integral."""
    coef = (np.random.rand(5) - 0.5) *4
    degree = np.random.normal(loc=4.0, scale=1, size=1)            # Random polynomial orders from 0 to 4
    degree = np.clip(np.rint(degree[0]),0,4)
    coef[degree.astype(int)+1:] =0
    
    x = np.zeros(t.shape)           # Initialize polynomial
    y = np.zeros(t.shape)           # Initialize derivative
    half = np.zeros(t.shape)        # Initialize half derivative
    integral = np.zeros(t.shape)    # Initialize integral

    x = coef[4] * t**4 + coef[3] * t**3 + coef[2] * t**2 + coef[1] * t**1 + coef[0]

    y = coef[1] + 2*coef[2]*t + 3*coef[3]* t**2 + 4*coef[4]*t**3

    half = coef[1]*1.12838*t**0.5 + coef[2]*1.50451*t**1.5 + coef[3]*1.80541*t**2.5 + coef[4]*2.06332*t**3.5    # General 4th order polynomial half oder derivative from Mathematica

    integral = coef[0]*t + (coef[1]*t**2)/2 + coef[2]*t**3/3 + coef[3]*t**4/4 + coef[4]*t**5/5

    point25 = (coef[1]*t**(3/4))/mp.gamma(7/4) + (2*coef[2]*t**(7/4))/mp.gamma(11/4) + (6*coef[3]*t**(11/4))/mp.gamma(15/4) + (24*coef[4]*t**(15/4))/mp.gamma(19/4)
    
    return x, y, half, integral, point25

############################################################################################################
## SIN X, Y, HALF, INTEGRAL ##
def sin_data_gen(t, N, data_dir):
    """Loads datasets if they exist; otherwise, creates and saves them."""
    x_path = os.path.join(data_dir, f'{N}/x_sin.npy')
    y_path = os.path.join(data_dir, f'{N}/y_sin.npy')
    half_path = os.path.join(data_dir, f'{N}/half_sin.npy')
    integral_path = os.path.join(data_dir, f'{N}/integral_sin.npy')
    point25_path = os.path.join(data_dir, f'{N}/point25_sin.npy')

    if os.path.exists(x_path) and os.path.exists(y_path) and os.path.exists(half_path) and os.path.exists(integral_path) and os.path.exists(point25_path):
        print("Sinusoidal Datasets already exist.")
        x = np.load(x_path)
        y = np.load(y_path)
        half = np.load(half_path)
        integral = np.load(integral_path)
        point25 = np.load(point25_path)

    else:
        # Create datasets
        if os.path.isdir(f"{data_dir}/{N}")==False:
            os.mkdir(f"{data_dir}/{N}")
        print("Creating new Sinusoidal datasets...")
        x, y, half, integral, point25 = create_sin_dataset(t, N)
        
        # Save datasets for future use
        np.save(x_path, x)
        np.save(y_path, y)
        np.save(half_path, half)
        np.save(integral_path, integral)
        np.save(point25_path, point25)
    
    return x, y, half, integral, point25

def create_sin_dataset(t, N):
    """Generates a dataset with N samples of sinusoidal functions."""
    D_in = len(t)  # Input dimension based on length of time vector

    x = np.zeros((N, D_in))  # Derivatives (input)
    y = np.zeros((N, D_in))  # Derivatives (input)
    half = np.zeros((N, D_in))  # Half-derivatives (label for middle layer)
    integral = np.zeros((N, D_in))  # Integrals (label for final output)
    point25 = np.zeros((N, D_in))

    for i in tqdm(range(N)):
        x_sample, y_sample, half_sample, integral_sample, point25_sample = single_sin_function(t)
        x[i, :] = x_sample
        y[i, :] = y_sample
        half[i, :] = half_sample
        integral[i, :] = integral_sample
        point25[i,:] = point25_sample
    
    return x, y, half, integral, point25

def single_sin_function(t):
    """Generates sinusoidal functions, their derivative, half-derivative, and integral."""
    n = 10
    #st = np.hstack([t - (n - i) for i in range(n*2 +1)])  # Corrected hstack usage

    amplitudes = np.random.rand()               # Random amplitudes in range [0, 1)
    frequencies = np.random.rand() * 6 * np.pi   # Random frequencies [0, 6π)
    phases = (np.random.rand() - 0.5) * np.pi     # Random phase shifts in range [-π/2, π/2]

    # Sinusoidal function
    x = amplitudes * np.sin(frequencies * t + phases)

    # Derivative of the sinusoidal function
    y = amplitudes * frequencies * np.cos(frequencies * t + phases)

    # Half Derivative (Assuming halfD_sin is defined)
    half = halfD_sin(t, amplitudes, phases, frequencies)

    # Integral of the sinusoidal function (Assuming integral_sin is defined)
    integral = integral_sin(t, amplitudes, phases, frequencies)

    point25 = (amplitudes* frequencies* np.sin(t**(3/4)))/(mp.gamma(7/4))

    return x, y, half, integral, point25

# Half derivative and Integral of Sinusoidal functions
mp.dps = 15
def halfD_sin(x, A, theta, omega):
    # Ensure inputs are numpy arrays for vectorized operations
    x_array = np.array(x, dtype=np.float64)
    A = float(A)
    theta = float(theta)
    omega = float(omega)

    # Precompute constants
    sqrt_pi = np.sqrt(np.pi)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    # Initialize an array to store the results
    value_x = np.zeros_like(x_array, dtype=np.float64)

    # Define a helper function that computes the value for a single x
    def compute_value(single_x):
        if single_x <= 0:
            # Handle x <= 0 to avoid division by zero or sqrt of negative number
            return np.nan  # or raise an error, or handle as appropriate

        # Convert single_x to mpmath float for high precision
        x_mp = mp.mpf(single_x)
        omega_mp = mp.mpf(omega)
        theta_mp = mp.mpf(theta)
        A_mp = mp.mpf(A)

        # Compute constants
        sqrt_pi_mp = mp.sqrt(mp.pi)
        sqrt_x_mp = mp.sqrt(x_mp)
        sin_theta_mp = mp.sin(theta_mp)
        cos_theta_mp = mp.cos(theta_mp)

        # First term: - (Sin[θ] / (√π √x))
        term1 = - (sin_theta_mp) / (sqrt_pi_mp * sqrt_x_mp)

        # Compute z = - (1/4) * x^2 * ω^2
        z = -0.25 * x_mp**2 * omega_mp**2

        # Hypergeometric functions
        hyp1 = mpmath.hyp1f2(1, 0.75, 1.25, z)
        hyp2 = mpmath.hyp1f2(1, 0.25, 0.75, z)

        # Gamma functions
        gamma_5_4 = mpmath.gamma(1.25)
        gamma_1_4 = mpmath.gamma(0.25)
        gamma_3_4 = mpmath.gamma(0.75)

        # Numerators
        numerator1 = (x_mp * omega_mp * cos_theta_mp * hyp1) / gamma_5_4
        numerator2 = (2 * sin_theta_mp * hyp2) / gamma_1_4
        numerator = numerator1 + numerator2

        # Second term: (√(π/2) * numerator) / (√x * Γ(3/4))
        sqrt_pi_over_2 = mp.sqrt(mp.pi / 2)
        term2 = (sqrt_pi_over_2 * numerator) / (sqrt_x_mp * gamma_3_4)

        # Final value
        value_mp = A_mp * (term1 + term2)

        return float(value_mp)  # Convert back to a regular float

    # Vectorize the helper function to apply it over arrays
    vectorized_compute_value = np.vectorize(compute_value)

    # Compute the values
    value_x = vectorized_compute_value(x_array)

    return value_x

def integral_sin(x, A, theta, omega):

    return A * ((np.sin(theta) * np.sin(x * omega) / omega) - (np.cos(theta) * np.cos(x * omega) / omega))


############################################################################################################
## SPLIT DATA ##
# Function to split data into training and testing sets
def split_data(x, y, half, train_ratio=0.9):
    """Splits the dataset into training and testing sets based on the train_ratio."""
    N = x.shape[0]
    train_size = int(train_ratio * N)

    x_train = x[:train_size]
    y_train = y[:train_size]
    half_train = half[:train_size]

    x_test = x[train_size:]
    y_test = y[train_size:]
    half_test = half[train_size:]

    return x_train, y_train, half_train, x_test, y_test, half_test
