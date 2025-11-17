import numpy as np

from numpy.polynomial.hermite_e import HermiteE, hermegauss

from scipy.special import hermitenorm, factorial, factorial2, erf

import matplotlib.pyplot as plt

#================================================
def inner_product(f1, f2, noSamples=100) -> float:
    '''
    Calculates the inner product of two functions f1 and f2 with a normalized gaussian weight
    using the Gauss-Hermite quadrature
    
    Args:
        f1   (callable): arbitrary function 1
        f2   (callable): arbitrary function 2
        noSamples (int): number of sample points used to compute the Gauss-Hermite quadrature
    
    Returns:
        float: inner product between f1 and f2
    '''
    # imports of the sample points and weights for the Gauss-Hermite quadrature with N terms
    x, w = hermegauss(noSamples)

    return np.sum(w*f1(x)*f2(x))/np.sqrt(2*np.pi)

#================================================
class ActivationFunction:
    '''
    Defines the general activation function class
    
    Attributes:
        g  (callable): activation function
        dg (callable): derivative of the activation function
    '''
    def __init__(self, g, dg):
        
        self.g = g
        self.dg = dg

        #self.norm = np.sqrt(inner_product(g, g))

        # initializes the lists with the Hermite coefficients
        self.coefs = []
        self.normalized_coefs = []
    
    #--------------------------------------------
    def coefficients(self, N=10, normalized=True, noSamples=25):
        '''
        Calculates the coefficients in an Hermite polynomial expansion up to order N
        
        Args:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
            noSamples   (int): number of samples used to compute the Gauss-Hermite quadrature of the inner products
        
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        # Generates the extra terms requested and stores them
        for n in range(len(self.coefs), N+1):
            cn = inner_product(self.g, hermitenorm(n), noSamples)
            
            self.coefs.append(cn)
            self.normalized_coefs.append(cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with a scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a activation function with the scaled argument
        '''
        new_g  = lambda x: self.g(scalar*x)
        new_dg = lambda x: scalar*self.dg(scalar*x)

        return ActivationFunction(new_g, new_dg)

    #--------------------------------------------
    def hermite_expansion(self, N=10):
        '''
        Function that represents the expansion in Hermite polynomials of the activation fucntion
        Parameters:
            N (int): highest order considered in the Hermite expansion of the activation function
        Returns:
            callable: polynomial expansion of the activation function up to order N
        '''
        coefs = self.coefficients(N, normalized=True)

        return HermiteE([coefs[n]/np.sqrt(factorial(n)) for n in range(N)])

    #--------------------------------------------
    def plot_g(self, interval=(-5,5), ax=None):
        '''
        Shows a plot of g
        Parameters:
            interval (tuple): tuple with the start and end points of the interval over which g will be plotted
        Returns:
            None
        '''
        if ax == None:
            fig, ax = plt.subplots()
        
        xmin, xmax = interval

        noPoints = int(abs(xmax-xmin)*100)
        x = np.linspace(xmin, xmax, noPoints)
        y = np.zeros_like(x)

        g = self.g

        for i in range(len(x)):
            y[i] = g(x[i])

        ax.plot(x, y)
        return ax

    #--------------------------------------------
    def plot_dg(self, interval=(-5,5), ax=None):
        '''
        Shows a plot of the derivative of g
        Parameters:
            interval (tuple): tuple with the start and end points of the interval over which g' will be plotted
        Returns:
            None
        '''
        if ax == None:
            fig, ax = plt.subplots()
            
        xmin, xmax = interval

        noPoints = int(abs(xmax-xmin)*100)
        x = np.linspace(xmin, xmax, noPoints)
        dg = self.dg

        plt.plot(x, dg(x))
        return ax
    
    #--------------------------------------------
    def plot_expansion(self, N=10, interval=(-5,5), ax=None):
        '''
        Shows a plot of the polynomial expansion of g
        Parameters:
            N          (int): highest order considered in the Hermite expansion of the activation function
            interval (tuple): tuple with the start and end points of the interval over which g_N will be plotted
        Returns:
            None
        '''
        if ax == None:
            fig, ax = plt.subplots()
        
        xmin, xmax = interval

        f = self.hermite_expansion(N)

        noPoints = int(abs(xmax-xmin)*100)
        x = np.linspace(xmin, xmax, noPoints)

        plt.plot(x, f(x))
        return ax

#================================================
class Error_Func(ActivationFunction):
    ''' Class that defines the Error Function activation function with parameters steepness
    '''
    def __init__(self, steepness=1., stretch=1.):
        self.name = f'erf'
        
        self.stretch = stretch
        self.steepness = steepness

        g  = lambda x: erf(steepness*x*stretch/np.sqrt(2))
        dg = lambda x: steepness*np.exp(-0.5*(steepness*x*stretch)**2)*np.sqrt(2/np.pi)

        ActivationFunction.__init__(self, g, dg)

    #--------------------------------------------
    def coefficients(self, N=10, normalized=True):
        '''
        Calculates the coefficients for the Error Function in a Hermite polynomial expansion up to order N
        Parameters:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        a = self.steepness*self.stretch

        # Generates the extra terms requested and stores them
        for n in range(len(self.coefs), N+1):
            
            if n%2 == 0: cn = 0

            else:
                cn = np.sqrt(2/np.pi) * (-1)**((n-1)/2) * factorial2(n-2) * (a/np.sqrt(1+a*a))**n
            
            self.coefs.append(cn)
            self.normalized_coefs.append(cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with the scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a Error Function activation function with stretched argument
        '''
        return Error_Func(steepness=self.steepness, stretch=scalar)

#================================================
class ReLU(ActivationFunction):
    ''' Class that defines the ReLU activation function with parameters slope and leak
    '''
    def __init__(self, slope=1., leak=0., stretch=1.):
        self.name = f'relu'
        
        self.stretch = stretch
        self.slope = slope
        self.leak = leak

        g  = lambda x: slope*x*stretch*(x>0) + leak*x*stretch*(x<0)
        dg = lambda x: slope*stretch*(x>0) + leak*stretch*(x<0)

        ActivationFunction.__init__(self, g, dg)

    #--------------------------------------------
    def coefficients(self, N=10, normalized=True):
        '''
        Calculates the coefficients for the ReLU in a Hermite polynomial expansion up to order N
        Parameters:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        a = self.slope*self.stretch

        # Generates the extra terms requested and stores them
        for n in range(len(self.coefs), N+1):
            
            if n == 0: cn = 1/np.sqrt(2*np.pi)

            elif n == 1: cn = 0.5

            elif n%2 != 0: cn = 0
            
            else:
                cn = (-1)**(0.5*(n-2)) * factorial2(n-3) / np.sqrt(2*np.pi)
            
            self.coefs.append(a*cn)
            self.normalized_coefs.append(a*cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with the scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a ReLU activation function with stretched argument
        '''
        return ReLU(slope=self.slope, leak=self.leak, stretch=scalar)

#================================================
class GELU(ActivationFunction):
    ''' Class that defines the GELU activation function with parameters steepness and shift
    '''
    def __init__(self, sharpness=1., stretch=1.):
        self.name = f'gelu'
        
        self.sharpness = sharpness
        self.stretch = stretch
        
        g  = lambda x: x*stretch*(1 + erf(sharpness*x*stretch/np.sqrt(2)))/2
        dg = lambda x: sharpness*x*stretch*np.exp(-0.5*(sharpness*x*stretch)**2)/np.sqrt(2*np.pi) + (1 + erf(sharpness*x*stretch/np.sqrt(2)))/2

        ActivationFunction.__init__(self, g, dg)

    #--------------------------------------------
    def coefficients(self, N=10, normalized=True):
        '''
        Calculates the coefficients for the GELU in a Hermite polynomial expansion up to order N
        Parameters:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        a = self.sharpness*self.stretch

        # Generates the extra terms requested and stores them
        for n in range(len(self.coefs), N+1):
            
            if n == 0: cn = a/np.sqrt(2*np.pi*(1+a*a))

            elif n == 1: cn = 1/2
            
            elif n%2 != 0: cn = 0
            
            else:
                cn = (1/np.sqrt(2*np.pi)) * (-1)**(n/2 + 1) * factorial2(n-3) * a**(n-1) * (n+a**2) / (1 + a*a)**((n+1)/2)
            
            self.coefs.append(self.stretch*cn)
            self.normalized_coefs.append(self.stretch*cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with the scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a GELU activation function with stretched argument
        '''
        return GELU(sharpness=self.sharpness, stretch=scalar)

#================================================
class Cosine(ActivationFunction):
    ''' Class that defines the Cosine activation function with parameters frequency and phase
    '''
    def __init__(self, frequency=1., phase=0., stretch=1.):
        self.name = f'cos'
        
        self.frequency = frequency
        self.phase = phase
        self.stretch = stretch

        g  = lambda x: np.cos(frequency*x*stretch - phase)
        dg = lambda x: -frequency*np.sin(frequency*x*stretch - phase)

        if np.isclose(g(0), 0.0):
            self.name = f'sin'

        ActivationFunction.__init__(self, g, dg)

    #--------------------------------------------
    def coefficients(self, N=10, normalized=True):
        '''
        Calculates the coefficients for the cosine in a Hermite polynomial expansion up to order N
        Parameters:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        k = self.frequency*self.stretch
        phi = self.phase

        # Generates the extra even terms requested and stores them
        for n in range(len(self.coefs), N+1):
            
            cn = np.exp(-k*k/2) * np.cos(phi - n*np.pi/2) * k**n
                
            self.coefs.append(cn)
            self.normalized_coefs.append(cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with the scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a cosine activation function with stretched argument
        '''
        return Cosine(frequency=self.frequency, phase=self.phase, stretch=scalar)

#================================================
class Softplus(ActivationFunction):
    ''' Class that defines the Softplus activation function for given parameters beta and shift
    '''
    def __init__(self, beta=1., stretch=1.):
        self.name = f'softplus'
        
        self.beta = beta
        self.stretch = stretch

        shift = 0

        g  = lambda x: np.log(1 + np.exp(beta*(x*stretch-shift)))/beta
        dg = lambda x: np.exp(beta*(x*stretch-shift))/(1 + np.exp(beta*(x*stretch-shift)))

        ActivationFunction.__init__(self, g, dg)

#================================================
class Swish(ActivationFunction):
    ''' Class that defines the Swish activation function for given parameters beta and shift
    '''
    def __init__(self, beta=1., shift=0.):
        self.name = f'swish'
        
        g  = lambda x: (x-shift)/(1 + np.exp(-beta*(x-shift)))
        dg = lambda x: (1 + (1 + beta*(x-shift))*np.exp(-beta*(x-shift)))/(1 + np.exp(-beta*(x-shift)))**2

        ActivationFunction.__init__(self, g, dg)

#================================================
class Exponential(ActivationFunction):
    ''' Class that defines the exponential activation function for given parameters beta and shift
    '''
    def __init__(self, beta=1., stretch=1.):
        self.name = f'exp'
        
        self.beta = beta
        self.stretch = stretch

        g  = lambda x: np.exp(beta*stretch*x)
        dg = lambda x: beta*stretch*np.exp(beta*stretch*x)

        ActivationFunction.__init__(self, g, dg)

    #--------------------------------------------
    def coefficients(self, N=10, normalized=True):
        '''
        Calculates the coefficients for the exponential in a Hermite polynomial expansion up to order N
        Parameters:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        a = self.stretch * self.beta

        # Generates the extra even terms requested and stores them
        for n in range(len(self.coefs), N+1):
            
            cn = np.exp(a*a/2) * a**n
                
            self.coefs.append(cn)
            self.normalized_coefs.append(cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with the scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a exp activation function with stretched argument
        '''
        return Exponential(beta=self.beta, stretch=scalar)

#================================================
class HyperbolicTangent(ActivationFunction):
    ''' Class that defines the tanh activation function for given parameters steepness and shift
    '''
    def __init__(self, steepness=1., shift=0.):
        self.name = f'tanh'
        
        g  = lambda x: np.tanh(steepness*(x - shift))
        dg = lambda x: steepness*(1 - np.tanh(steepness*(x - shift))**2)

        ActivationFunction.__init__(self, g, dg)

#================================================
class Piecewise_Linear(ActivationFunction):
    ''' Class that defines a piecewise linear activation function for given parameters a, b, c and s
    '''
    def __init__(self, a, b, c, s, stretch=1.):
        self.name = f'PL(a={a}, b={b}, c={c}, s={s})'
        self.name_short = f'PL_{{{a}{b}{c}{s}}}'
        
        self.params = (a, b, c, s)
        self.stretch = stretch

        g = lambda x: ((stretch * c * (x + s / stretch) - a * s) * (x < -s / stretch) +
               (stretch * a * x) * ((-s / stretch <= x) & (x <= s / stretch)) +
               (stretch * b * (x - s / stretch) + a * s) * (x > s / stretch))
        dg = lambda x: (stretch*c*(x<-s/stretch) + stretch*a*((-s/stretch <= x) & (x<=s/stretch)) + stretch*b*(s/stretch<x))

        ActivationFunction.__init__(self, g, dg)

    #--------------------------------------------
    def coefficients(self, N=10, normalized=True):
        '''
        Calculates the coefficients for the piecewise linear function in a Hermite polynomial expansion up to order N
        Parameters:
            N           (int): highest order considered in the Hermite expansion of the activation function
            normalized (bool): bool variable that determines if you want (`True`) the coefficients normalized (devided by sqrt(n!)) or not (`False`)
        Returns:
            np.ndarray: array with the Hermite coefficients up to order N
        '''
        a, b, c, s = self.params

        a = a*self.stretch
        b = b*self.stretch
        c = c*self.stretch
        s = s/self.stretch

        phi = np.exp(-s*s/2)/np.sqrt(2*np.pi)

        # Generates the extra terms requested and stores them
        for n in range(len(self.coefs), N+1):
            
            if n == 0:
                cn = (b-c)*(phi - s*(1 - erf(s/np.sqrt(2)))/2)

            elif n == 1:
                cn = a + (b - 2*a + c)*(1 - erf(s/np.sqrt(2)))/2
            
            elif n%2 == 0:
                cn = (b-c)*phi*hermitenorm(n-2)(s)
            
            else:
                cn = (b - 2*a + c)*phi*hermitenorm(n-2)(s)
            
            self.coefs.append(cn)
            self.normalized_coefs.append(cn/np.sqrt(factorial(n)))

        if normalized:
            return np.array(self.normalized_coefs[:N+1])
        else:
            return np.array(self.coefs[:N+1])
    
    #--------------------------------------------
    def scaled_argument(self, scalar):
        '''
        Defines another activation function with the scaled argument
        Parameters:
            scalar (float): a factor by which we scale the argument of the activation function
        Returns:
            ActivationFunction: a exp activation function with stretched argument
        '''
        a, b, c, s = self.params
        return Piecewise_Linear(a, b, c, s, stretch=scalar)