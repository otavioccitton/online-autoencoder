import numpy as np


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
        