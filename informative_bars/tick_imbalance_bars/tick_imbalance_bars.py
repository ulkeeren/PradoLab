import numpy as np
from data_sources.streamers import BasicAggTradeStreamer

class TickImbalanceBars:
    def __init__(self, symbol):
        self.trade_streamer_ = AggTradeStreamer(symbol)

    def tick_rule(self):
        #Implements the tick-rule mentioned in de Prado's book Advances in Financial ML
        #TODO: set initial value b0 to the immediate previous tick bar's ending value
        tick_signs = np.where(self.price_vector_ == 0, 0,abs(self.price_vector_)/self.price_vector_)
        return tick_signs
    
    def tick_imbalance_T(self):
        # Returns the tick balance at given time T
        return np.sum(self.tick_rule())
    
    
        


tib = TickImbalanceBars(np.array([-3,4,-5,6,0,8],dtype="int"),np.array([2,3,6,1,2,3,5]))
print(tib.tick_imbalance_T())