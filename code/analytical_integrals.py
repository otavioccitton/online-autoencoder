import numpy as np

#------------------------------------------------
def I2_erf(C: np.ndarray) -> float:
    '''
    Calculates the I2 integral for the erf activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: I2 for the erf activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C22 = C[1,1]

    return 2*np.arcsin(C12/np.sqrt((1+C11)*(1+C22)))/np.pi

#------------------------------------------------
def J2_erf(C: np.ndarray) -> float:
    '''
    Calculates the J2 integral for the erf activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: J2 for the erf activation function
    '''
    # C11 = C[0,0] not used
    C12 = C[0,1]
    C22 = C[1,1]

    return np.sqrt(2/(np.pi*(1+C22)))*C12

#------------------------------------------------
def I21_erf(C: np.ndarray) -> float:
    '''
    Calculates the I21 integral for the erf activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: I21 for the erf activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    # C22 = C[1,1] not used

    return np.sqrt(2/np.pi)*C12/(1+C11)**1.5

#------------------------------------------------
def I22_erf(C: np.ndarray) -> float:
    '''
    Calculates the I22 integral for the erf activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: I22 for the erf activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C22 = C[1,1]

    return np.sqrt(2/np.pi)*(C22*(1+C11) - C12**2)/(1+C11)**1.5

#------------------------------------------------
def I3_erf(C: np.ndarray) -> float:
    '''
    Calculates the I3 integral for the erf activation function
    using the analytical expression derived by Saad & Solla
    Parameters:
        C (np.ndarray): 3 x 3 Correlation matrix
    Returns:
        float: I3 for the erf activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    # C22 = C[1,1] #not used
    C23 = C[1,2]
    C33 = C[2,2]

    Lambda_3 = (1+C11)*(1+C33) - C13**2

    return 2*(C23*(1+C11) - C12*C13)/((1+C11)*np.pi*np.sqrt(Lambda_3))

#------------------------------------------------
def I4_erf(C: np.ndarray) -> float:
    '''
    Calculates the I4 integral for the erf activation function
    using the analytical expression derived by Saad & Solla
    Parameters:
        C (np.ndarray): 4 x 4 Correlation matrix
    Returns:
        float: I4 for the erf activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    C14 = C[0,3]
    C22 = C[1,1]
    C23 = C[1,2]
    C24 = C[1,3]
    C33 = C[2,2]
    C34 = C[2,3]
    C44 = C[3,3]

    Lambda_4 = (1+C11)*(1+C22) - C12**2
    Lambda_0 = Lambda_4*C34 - (1+C11)*C23*C24 - (1+C22)*C13*C14 + C12*C13*C24 + C12*C14*C23
    Lambda_1 = (1+C33)*Lambda_4 - (1+C11)*C23**2 - (1+C22)*C13**2 + 2*C12*C13*C23
    Lambda_2 = (1+C44)*Lambda_4 - (1+C11)*C24**2 - (1+C22)*C14**2 + 2*C12*C14*C24

    return 4*np.arcsin(Lambda_0/np.sqrt(Lambda_1*Lambda_2))/((np.pi**2)*np.sqrt(Lambda_4))

#------------------------------------------------
def I2_relu(C: np.ndarray) -> float:
    '''
    Calculates the I2 integral for the ReLU activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: I2 for the ReLU activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C22 = C[1,1]

    return C12/4 + C12*np.arcsin(C12/np.sqrt(C11*C22))/(2*np.pi) + np.sqrt(C11*C22 - C12*C12)/(2*np.pi)

#------------------------------------------------
def I3_relu(C: np.ndarray) -> float:
    '''
    Calculates the I3 integral for the ReLU activation function
    using the analytical expression derived by Straat & Biehl
    Parameters:
        C (np.ndarray): 3 x 3 Correlation matrix
    Returns:
        float: I3 for the ReLU activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    # C22 = C[1,1] #not used
    C23 = C[1,2]
    C33 = C[2,2]

    return C12*np.sqrt(abs(C11*C33 - C13*C13))/(2*np.pi*C11) + C23*np.arcsin(C13/np.sqrt(C11*C33))/(2*np.pi) + C23/4

#------------------------------------------------
def I2_gelu(C: np.ndarray) -> float:
    '''
    Calculates the I2 integral for the GELU activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: I2 for the GELU activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C22 = C[1,1]

    gamma2 = 1 #gamma^2

    det = C11*C22 - C12*C12

    Lambda = (1 + gamma2*C11)*(1 + gamma2*C22)

    return C12/4 + C12*np.arcsin(gamma2*C12/np.sqrt(Lambda))/(2*np.pi) + ((gamma2**3)*C11*C22*det + gamma2*(gamma2*C11*C22*(C11 + C22) + C11*C22 + C12*C12))/(2*np.pi*Lambda*np.sqrt(gamma2*gamma2*det + gamma2*(C11 + C22) + 1))

#------------------------------------------------
def I3_gelu(C: np.ndarray) -> float:
    '''
    Calculates the I3 integral fo the GELU activation function
    Parameters:
        C (np.ndarray): 3 x 3 Correlation matrix
    Returns:
        float: I3 for the GELU activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    # C22 = C[1,1] #not used
    C23 = C[1,2]
    C33 = C[2,2]

    Lambda = (1+C11)*(1+C33) - C13*C13

    D11 = -C13*(1 + C33 + 3*Lambda + C11*(1 + C33 + Lambda))/(4*np.pi*(1+C11)*(1+C11)*np.sqrt(Lambda**3))
    D13 = (1 + C33 + Lambda)/(2*np.pi*np.sqrt(Lambda**3))
    D33 = -C13*(1 + C33 + Lambda)/(4*np.pi*(1+C33)*np.sqrt(Lambda**3))

    return 2*C12*C13*D11 + (C12*C33 + C13*C23)*D13 + 2*C23*C33*D33 + C13*C23/(2*np.pi*(1+C11)*np.sqrt(Lambda)) + C23*np.arctan(C13/np.sqrt(Lambda))/(2*np.pi) + C23/4

#------------------------------------------------
def I2_exp(C: np.ndarray) -> float:
    '''
    Calculates the I2 integral fo the exponential activation function
    Parameters:
        C (np.ndarray): 2 x 2 Correlation matrix
    Returns:
        float: I2 for the exp activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C22 = C[1,1]
    
    a = 1
    phi = 0

    return np.exp(a*a*(C11+2*C12+C22)/2 - 2*a*phi)

#------------------------------------------------
def I3_exp(C: np.ndarray) -> float:
    '''
    Calculates the I3 integral fo the exponential activation function
    Parameters:
        C (np.ndarray): 3 x 3 Correlation matrix
    Returns:
        float: I3 for the exp activation function
    '''
    a = 1
    phi = 0

    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    # C22 = C[1,1] #not used
    C23 = C[1,2]
    C33 = C[2,2]

    return a*(C12+C23)*np.exp(a*a*(C11+2*C13+C33)/2 - 2*a*phi)

#------------------------------------------------
def I4_exp(C: np.ndarray) -> float:
    '''
    Calculates the I4 integral fo the exponential activation function
    Parameters:
        C (np.ndarray): 4 x 4 Correlation matrix
    Returns:
        float: I4 for the exp activation function
    '''
    C11 = C[0,0]
    C12 = C[0,1]
    C13 = C[0,2]
    C14 = C[0,3]
    C22 = C[1,1]
    C23 = C[1,2]
    C24 = C[1,3]
    C33 = C[2,2]
    C34 = C[2,3]
    C44 = C[3,3]

    a = 1
    phi = 0

    return a*a*np.exp(a*a*(C11 + C22 + C33 + C44 + 2*(C12 + C13 + C14 + C23 + C24 + C34))/2 - 4*a*phi)