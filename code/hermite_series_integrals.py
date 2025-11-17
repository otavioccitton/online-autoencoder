import numpy as np
from numpy.polynomial.hermite_e import hermegauss

from scipy.special import factorial, hermitenorm, binom

#------------------------------------------------
def I2_series(C, gA, gB, N=10) -> float:
    '''
    Computes the I2 integral for a system with two different activation functions
    Parameters:
        C          (np.ndarray): 2 x 2 correlation matrix
        gA (ActivationFunction): activation function A
        gB (ActivationFunction): activation function B
        N                 (int): highest order considered in the Hermite expansion of the activation functions
    Returns
        float: I2 integral approximation
    '''
    # standard deviations
    std1, std2 = np.sqrt(np.diagonal(C))

    # defines the new functions with properly scaled arguments
    g1 = gA.scaled_argument(std1)
    g2 = gB.scaled_argument(std2)

    # correlation
    rho = C[0,1]/(std1*std2)

    # vector with the powers of rho up until N
    rho_powers = np.array([rho**n for n in range(N+1)])

    # computes all the projection coefficients of gA and gB onto the Hermite polynomial basis up to order N
    g1_coeffs = g1.coefficients(N, normalized=True)
    g2_coeffs = g2.coefficients(N, normalized=True)

    return np.sum(g1_coeffs*g2_coeffs*rho_powers)

#------------------------------------------------
def J2_series(C, g) -> float:
    '''
    Computes the J2 integral for a system with two different activation functions
    Parameters:
        C         (np.ndarray): 2 x 2 correlation matrix
        g (ActivationFunction): activation function
    Returns
        float: J2 integral approximation
    '''
    # standard deviations
    std1, std2 = np.sqrt(np.diagonal(C))

    # defines the new function with properly scaled argument
    g_scaled = g.scaled_argument(std2)

    # correlation
    rho = C[0,1]/(std1*std2)

    # computes all the projection coefficients of gA and gB onto the Hermite polynomial basis up to order N
    coeffs_list = g_scaled.coefficients(1)
    
    H1_coef = coeffs_list[1]

    return rho*std1*H1_coef

#------------------------------------------------
def I21_series(C, g) -> float:
    '''
    Computes the I21 integral for a system with two different activation functions
    Parameters:
        C         (np.ndarray): 2 x 2 correlation matrix
        g (ActivationFunction): activation function
    Returns
        float: I21 integral approximation
    '''
    # standard deviations
    std1, std2 = np.sqrt(np.diagonal(C))

    # defines the new function with properly scaled argument
    g_scaled = g.scaled_argument(std1)

    # correlation
    rho = C[0,1]/(std1*std2)

    # computes all the projection coefficients of gA and gB onto the Hermite polynomial basis up to order N
    coeffs_list = g_scaled.coefficients(3)
    
    H1_coef = coeffs_list[1]
    H3_coef = coeffs_list[3]

    return rho*std2*(H1_coef + H3_coef)

#------------------------------------------------
def I22_series(C, g) -> float:
    '''
    Computes the I22 integral for a system with two different activation functions
    Parameters:
        C         (np.ndarray): 2 x 2 correlation matrix
        g (ActivationFunction): activation function
    Returns
        float: I22 integral approximation
    '''
    # standard deviations
    std1, std2 = np.sqrt(np.diagonal(C))

    # defines the new function with properly scaled argument
    g_scaled = g.scaled_argument(std1)

    # correlation
    rho = C[0,1]/(std1*std2)

    # computes all the projection coefficients of gA and gB onto the Hermite polynomial basis up to order N
    coeffs_list = g_scaled.coefficients(3)
    
    H1_coef = coeffs_list[1]
    H3_coef = coeffs_list[3]

    return (std2**2/std1)*(H1_coef + H3_coef*rho**2)

#------------------------------------------------
def I3_series(C, gA, gB, N=10) -> float:
    '''
    Computes the I3 integral for a system with two different activation functions
    Parameters:
        C          (np.ndarray): 3 x 3 correlation matrix
        gA (ActivationFunction): activation function A
        gB (ActivationFunction): activation function B
        N                 (int): highest order considered in the Hermite expansion of the activation functions
    Returns
        float: I3 integral approximation
    '''
    # standard deviations vector
    std = np.sqrt(np.diagonal(C))

    # defines the new functions with properly scaled arguments
    g1 = gA.scaled_argument(std[0])
    g3 = gB.scaled_argument(std[2])

    # computes the (inverse) transformation T that normalizes C
    T_inv = np.diag(1/std)

    # normalized covariance matrix
    C_norm = (T_inv)@C@(T_inv)

    # correlations
    rho12 = C_norm[0,1]
    rho13 = C_norm[0,2]
    rho23 = C_norm[1,2]

    # vector with the powers of rho up until N
    rho13_powers_factor = np.array([rho13**n/factorial(n) for n in range(N+1)])

    # computes all the projection coefficients of gA and gB onto the Hermite polynomial basis up to order N
    g1_coeffs = g1.coefficients(N, normalized=False)
    g3_coeffs = g3.coefficients(N, normalized=False)

    sum1 = np.sum(rho13_powers_factor[:N-1]*g1_coeffs[2:]*g3_coeffs[0:N-1])
    sum2 = np.sum(rho13_powers_factor[:N]*g1_coeffs[1:]*g3_coeffs[1:])

    return (rho12*sum1 + rho23*sum2)*std[1]/std[0]

#------------------------------------------------
def I4_series(C, gS, gA, gB, indices) -> float:
    '''
    Computes the I4 integral for a system with two different activation functions
    Parameters:
        C          (np.ndarray): 4 x 4 correlation matrix
        gA (ActivationFunction): activation function A
        gB (ActivationFunction): activation function B
        indices    (np.ndarray): array with the indices that the I4 must be evaluated
    Returns
        float: I4 integral approximation
    '''
    # standard deviations vector
    std = np.sqrt(abs(np.diagonal(C)))

    # defines the new functions with properly scaled arguments
    g1 = gS.scaled_argument(std[0])
    g2 = gS.scaled_argument(std[1])
    g3 = gA.scaled_argument(std[2])
    g4 = gB.scaled_argument(std[3])

    # computes the Hermite coefficients for the scaled argument functions
    g1_coeffs = g1.coefficients(np.max(indices)+1, normalized=False)
    g2_coeffs = g2.coefficients(np.max(indices)+1, normalized=False)
    g3_coeffs = g3.coefficients(np.max(indices), normalized=False)
    g4_coeffs = g4.coefficients(np.max(indices), normalized=False)

    # computes the (inverse) transformation, T, that normalizes C
    T_inv = np.diag(1/std)

    # normalized covariance matrix
    C_norm = (T_inv)@C@(T_inv)

    # correlations
    rho12 = C_norm[0,1]
    rho13 = C_norm[0,2]
    rho14 = C_norm[0,3]
    rho23 = C_norm[1,2]
    rho24 = C_norm[1,3]
    rho34 = C_norm[2,3]
    
    I4_sum = 0

    for n12, n13, n14, n23, n24, n34 in indices:

        n1 = n12 + n13 + n14
        n2 = n12 + n23 + n24
        n3 = n13 + n23 + n34
        n4 = n14 + n24 + n34

        # coefficients in the Hermite polynomial expansion
        cn1 = g1_coeffs[n1+1]
        cn2 = g2_coeffs[n2+1]
        cn3 = g3_coeffs[n3]
        cn4 = g4_coeffs[n4]

        # correlations powers and combinatorial factors
        corr_powers = (rho12**n12) * (rho13**n13) * (rho14**n14) * (rho23**n23) * (rho24**n24) * (rho34**n34)

        comb_factor = factorial(n12) * factorial(n13) * factorial(n14) * factorial(n23) * factorial(n24) * factorial(n34) 

        I4_sum += corr_powers * cn1 * cn2 * cn3 * cn4 / comb_factor

    return I4_sum/(std[0]*std[1])

#------------------------------------------------
def I4_series_relu(C, g, indices) -> float:
    '''
    Computes the I4 integral for a system with two different activation functions
    Parameters:
        C          (np.ndarray): 4 x 4 correlation matrix
        gA (ActivationFunction): activation function A
        gB (ActivationFunction): activation function B
        indices    (np.ndarray): array with the indices that the I4 must be evaluated
    Returns
        float: I4 integral approximation
    '''
    # check if there are any degenerecencies in the covariance matrix
    for i in range(4):
        for j in range(i+1, 4):

            # if two degenerate rows are found, we calculate I4 using its low dimensional reduction
            if (C[i,np.delete(np.arange(4),i)] == C[j,np.delete(np.arange(4),j)]).all:

                new_idx = np.ix_(np.delete(np.arange(4),i), np.delete(np.arange(4),i))

                # if the two degenerate rows/columns are 3 and 4 uses the type 2 reduction
                if (i,j) == (2,3):
                    return I4_relu_reduction_2(C[new_idx])
                
                # otherwise, uses the type 1 reduction
                else:
                    return I4_relu_reduction_1(C[new_idx])

    # standard deviations vector
    std = np.sqrt(abs(np.diagonal(C)))

    # computes the (inverse) transformation, T, that normalizes C
    T_inv = np.diag(1/std)

    # normalized covariance matrix
    C_norm = (T_inv)@C@(T_inv)

    # correlations
    rho12 = C_norm[0,1]
    rho13 = C_norm[0,2]
    rho14 = C_norm[0,3]
    rho23 = C_norm[1,2]
    rho24 = C_norm[1,3]
    rho34 = C_norm[2,3]

    # computes the Hermite coefficients for the scaled argument functions
    g_coeffs = g.coefficients(np.max(indices)+1, normalized=False)


    # if there is no singularity in the matrix C computes the integral using the Hermite polynomial based series
    I4_sum = 0

    for n12, n13, n14, n23, n24, n34 in indices:

        n1 = n12 + n13 + n14
        n2 = n12 + n23 + n24
        n3 = n13 + n23 + n34
        n4 = n14 + n24 + n34

        # coefficients in the Hermite polynomial expansion
        cn1 = g_coeffs[n1+1]
        cn2 = g_coeffs[n2+1]
        cn3 = g_coeffs[n3]
        cn4 = g_coeffs[n4]

        # correlations powers and combinatorial factors
        corr_powers = (rho12**n12) * (rho13**n13) * (rho14**n14) * (rho23**n23) * (rho24**n24) * (rho34**n34)

        comb_factor = factorial(n12) * factorial(n13) * factorial(n14) * factorial(n23) * factorial(n24) * factorial(n34)

        I4_sum += corr_powers * cn1 * cn2 * cn3 * cn4 / comb_factor
    
    return I4_sum*std[2]*std[3]

#------------------------------------------------
def I4_relu_reduction_1(C: np.ndarray):
    ''' Calculates the 3-dim reduction of type 1 of the I4 integral for the ReLU activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    C22 = C[1,1]
    C23 = C[1,2]
    C33 = C[2,2]

    rho12 = min(max(C12/np.sqrt(abs(C11*C22)), -1), 1)
    rho13 = min(max(C13/np.sqrt(abs(C11*C33)), -1), 1)
    rho23 = min(max(C23/np.sqrt(abs(C22*C33)), -1), 1)

    det12 = max(C11*C22 - C12**2, 0)
    det13 = max(C11*C33 - C13**2, 0)
    det23 = max(C22*C33 - C23**2, 0)

    P3 = 1/8 + (np.arcsin(rho12) + np.arcsin(rho13) + np.arcsin(rho23))/(4*np.pi)

    return C23*P3 + (C13*np.sqrt(det12)/C11 + C12*np.sqrt(det13)/C11 + np.sqrt(det23))/(4*np.pi)

#------------------------------------------------
def I4_relu_reduction_2(C: np.ndarray):
    ''' Calculates the 3-dim reduction of type 2 of the I4 integral for the ReLU activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    C22 = C[1,1]
    C23 = C[1,2]
    C33 = C[2,2]

    rho12 = min(max(C12/np.sqrt(abs(C11*C22)), -1), 1)
    rho13 = min(max(C13/np.sqrt(abs(C11*C33)), -1), 1)
    rho23 = min(max(C23/np.sqrt(abs(C22*C33)), -1), 1)

    det12 = max(C11*C22 - C12**2, 0)
    det13 = max(C11*C33 - C13**2, 0)
    det23 = max(C22*C33 - C23**2, 0)

    P3 = 1/8 + (np.arcsin(rho12) + np.arcsin(rho13) + np.arcsin(rho23))/(4*np.pi)

    if det12 == 0:
        return C33*P3 + (C23*np.sqrt(det23)/C22 + C13*np.sqrt(det13)/C11)/(4*np.pi)
    else:
        return C33*P3 + (C23*np.sqrt(det23)/C22 + C13*np.sqrt(det13)/C11 - (C12*C13*C13/C11 + C12*C23*C23/C22 - 2*C13*C23)/np.sqrt(det12))/(4*np.pi)