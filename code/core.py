import numpy as np

from analytical_integrals import I2_erf, J2_erf, I21_erf, I22_erf, I3_erf
from hermite_series_integrals import I2_series, J2_series, I21_series, I22_series, I3_series

#==============================================================================
class AutoEncoder:
    '''
    Class for the shallow autoencoder
    '''
    def __init__(self, K, g):

        self.activation = g
        self.noInternalUnits =K

#==============================================================================
class OnlineLearning:
    '''
    Class for the online learning scenario
    '''
    def __init__(self, autoencoder, data_cov):
        
        self.autoencoder = autoencoder

    #--------------------------------------------------------------------------
    def generalization_error(self, state):
        '''
        Computes the generalization error
        '''
        if self.autoencoder.activation.name == 'erf':
            I2 = I2_erf
            J2 = J2_erf
            I21 = I21_erf
            I22 = I22_erf
            I3 = I3_erf
        else:
            I2 = I2_series
            J2 = J2_series
            I21 = I21_series
            I22 = I22_series
            I3 = I3_series

        