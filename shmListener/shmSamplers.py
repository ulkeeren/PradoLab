import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import psycopg2 as pg
import threading
import numpy as np

#TODO: Her asset için bi threshold belirle, mümkünse massive api'dan çek (sadece geçen günün vwap, varsa twap'ını ona göre şimdilik dinamik belirle threshold'u)


class BaseSampler: #BaseSampler is implemented as TickBarSampler

    # All the samplers are designed to launch a new thread to process upon a new subscribers arrival (AggregateTradeData)

    def __init__(self, symbols:list,symbol_threshold_dict:dict):
        self.symbols = symbols
        self.thread_dict = {} # {symbol:{threadName: symbolThread,threshold:int}}
        self.shm_handles = []
        self.timescaleSchema = "CryptoTick"
        self.symbol_threshold_dict = symbol_threshold_dict
        

    def _createShmArrays(self,shm_dict:dict):
        temp_dict = {}
        for symbol in self.symbols:
            temp_shm = SharedMemory(create=False,name=shm_dict[symbol][0].name)
            temp_dict[symbol] = [np.ndarray((500,6),dtype=np.float64,buffer=temp_shm.buf),shm_dict[symbol][1]]
            self.shm_handles.append(temp_shm)
        print("Shared symbol arrays created successfully in sampler")

        return temp_dict
    
    def _checkShmNames(self):
        for shm in self.shm_handles:
            print("Creating shm with name (sampler side): ", shm.name)
    
    def _createTimescaleCursor(self):
        self.conn = pg.connect("dbname=CryptoData user=postgres password=postgres")
        self.cursor = self.conn.cursor()
    
    def _insertData(self,barInfo):
        #INSERT INTO "CryptoTick".btc_tick VALUES( NOW(),'btc',100.00,100.00,100.00,100.00,1,1,1) RETURNING *
        sql = f"INSERT INTO \"{self.timescaleSchema}\".{barInfo[0]} VALUES(NOW(),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
        self.cursor.execute(sql,barInfo[1:])
        self.conn.commit()


    def run(self,shm_dict:dict,process_stop = mp.Event):
        self._shared_array_dict = self._createShmArrays(shm_dict)
        self._checkShmNames()
        for s in self.symbols:
            work_thread = threading.Thread(target=self.work,name=s,args=[self._shared_array_dict[s],process_stop,self.symbol_threshold_dict[s]])
            self.thread_dict[s] = work_thread
            work_thread.start()
        
        self._createTimescaleCursor()
        
        try:
            process_stop.wait()

        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Sampler Process...")

        for thread in self.thread_dict.values():
            thread.join()

    #Override this to change sampleing type
    def update_work_counter(self,**kwargs):
        return kwargs["actualTradesCounter"]

    def work(self,shm_list:list,process_stop:mp.Event,threshold=10000): # type: ignore
        trades = []

        #Threshold comparator
        counter = 0 

        #Actual trades counter
        actual_trades_counter = 0
        
        #Sellside-buyside volume counter
        bar_negative_quantity = 0
        bar_positive_quantity = 0

        #Sellside-buyside dollar counter
        bar_negative_counter = 0
        bar_positive_counter = 0

        #Shared Mem Local Index Tracker
        local_index = 0

        while not process_stop.is_set():

            if local_index < shm_list[1].value:
                data = shm_list[0][local_index % 500]

                c = data[0]
                qty = data[1]
                trades.append(c)

                is_market_maker = data[5]

                #---------------------------------------------Bar Statistics Start

                #Update actual trades counter
                actual_trades_counter += 1 + data[3] - data[2]

                #Update buyside and sellside statistics
                if is_market_maker:
                    bar_negative_quantity+=qty
                    bar_negative_counter += c*qty
                    
                else:
                    bar_positive_quantity+=qty
                    bar_positive_counter += c*qty

                #---------------------------------------------Bar Statistics End

                #Update sampling threshold counter
                counter = self.update_work_counter(actualTradesCounter = actual_trades_counter,barPositiveCounter=bar_positive_counter,barNegativeCounter = bar_negative_counter,barPositiveQuantity = bar_positive_quantity, barNegativeQuantity = bar_negative_quantity) 
                local_index += 1

            if abs(counter)>=threshold:
                trades_np = np.asarray(trades)
                print(f"\n{threading.current_thread().name} {type(self).__name__} sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"\nNum of aggTrades: {trades_np.size}\nNum of actual trades: {actual_trades_counter}\n\n\n-------Volume--------\nVolume of buyside trades: {bar_positive_quantity}\nVolume of sellside trades: {bar_negative_quantity}\nDelta Volume: {bar_positive_quantity-bar_negative_quantity}\nAbsolute Volume: {bar_positive_quantity+bar_negative_quantity}\n------Dollar--------\nBuyside Dollars: {bar_positive_counter}\nSellside Dollars: {bar_negative_counter}\nDelta Dollars: {bar_positive_counter-bar_negative_counter}\nAbsolute Dollar Trade: {bar_positive_counter+bar_negative_counter}\n\n")
                
                #barInformation = (symbol,o,h,l,c,aggTrades,trades,buyside volume,sellside volume,Net Volume,Absolute Volume,buyside dollars,sellside dollars,Net Dollar Trade, Absolute Dollar Trade) #TODO: update barInformation
                barInformation = (threading.current_thread().name,trades_np[0],trades_np.max(),trades_np.min(),trades_np[-1],trades_np.size,actual_trades_counter,bar_positive_quantity,bar_negative_quantity,bar_positive_quantity-bar_negative_quantity,bar_positive_quantity+bar_negative_quantity,bar_positive_counter,bar_negative_counter,bar_positive_counter-bar_negative_counter,bar_positive_counter+bar_negative_counter)
                barInfoToSend = tuple(map(lambda x: x.item() if hasattr(x, "item") else x, barInformation))
                self._insertData(barInfoToSend)

                counter=0

                actual_trades_counter = 0

                bar_negative_counter = 0
                bar_positive_counter = 0

                bar_negative_quantity= 0
                bar_positive_quantity= 0

                trades = []

class DollarSampler(BaseSampler):
    def __init__(self, symbols, symbol_threshold_dict:dict):
        super().__init__(symbols,symbol_threshold_dict)
        self.timescaleSchema = "CryptoDollar"

    def update_work_counter(self, **kwargs):
        return kwargs["barPositiveCounter"] - kwargs["barNegativeCounter"]


class VolumeSampler(BaseSampler):
    def __init__(self, symbols,symbol_threshold_dict:dict):
        super().__init__(symbols,symbol_threshold_dict)
        self.timescaleSchema = "CryptoVolume"

    def update_work_counter(self, **kwargs):
        return kwargs["barPositiveQuantity"] - kwargs["barNegativeQuantity"]


    

    

        
        


        
        
        
        