import multiprocessing as mp
import queue
import threading
import numpy as np

class BaseSampler: #BaseSampler is implemented as TickBarSampler

    #TODO: Make all queues thread-local

    # All the samplers are designed to launch a new thread to process upon a new subscribers arrival (AggregateTradeData)
    # 
    # Impelement a queue.Queue for all processes to signal if they are alive or not to determine whether to join that thread or not  

    def __init__(self, symbols:list):
        self.symbols = symbols
        self.thread_dict = {} # {symbol:{threadName: symbolThread,threshold:int}}

    def run(self,conn_dict:dict,sampling_dict:dict,process_stop = mp.Event):
        for s in self.symbols:
            work_thread = threading.Thread(target=self.work,name=s,args=[conn_dict[s],sampling_dict[s],process_stop])
            self.thread_dict[s] = work_thread
            work_thread.start()
        
        try:
            process_stop.wait()

        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Sampler Process...")
        
        finally:
            for thread in self.thread_dict.values():
                thread.join()
    
    # Override this function without changing parameters in order to implement other sampling methods
    def work(self,conn_queue:mp.Queue,sampling_queue:mp.Queue,process_stop:mp.Event,threshold=1000): # type: ignore
        #TODO: Change here to fork another thread with target as sample()

        trades = []
        counter = 0
        barQty = 0

        while not process_stop.is_set():

            if not conn_queue.empty():
                data = conn_queue.get_nowait()
                c = data[0]
                qty = data[1]
                trades.append(c)
                barQty+=qty
                counter+= 1 + data[3] - data[2] # last trade id - first trade id

            if counter>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                #sampling_queue.put_nowait([o,h,l,c])
                trades_np = np.asarray(trades)
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} TickBar sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"Num of aggTrades: {trades_np.size}\nNum of actual trades: {counter}\nVolume of trades: {barQty}\nMean price of trades: {trades_np.sum()/trades_np.size}")
                barQty=0
                counter=0
                trades = []

        
        conn_queue.close()

class DollarSampler(BaseSampler):
    def work(self, conn_queue, sampling_queue, process_stop, threshold=1000000):
        #TODO: Change here to fork another thread with target as sample()

        barQty = 0
        counter = 0
        trades = []

        while not process_stop.is_set():
            if not conn_queue.empty():
                data = conn_queue.get_nowait()

                c = data[0]
                qty = data[1]
                trades.append(c)
                
                barQty+=qty
                counter+= c*qty # last trade id - first trade id

            if counter>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                trades_np = np.asarray(trades)
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} dollar sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"Num of aggTrades: {trades_np.size}\nVolume of trades: {barQty}\nMean price of trades: {trades_np.sum()/trades_np.size}\nTotal Dollar Trade: {trades_np.sum()*barQty}")
                barQty=0
                counter=0
                trades = []

        conn_queue.close()

class VolumeSampler(BaseSampler):
    def work(self, conn_queue, sampling_queue, process_stop, threshold=500):
        #TODO: Change here to fork another thread with target as sample()

        counter = 0
        trades = []

        while not process_stop.is_set():
            if not conn_queue.empty():
                data = conn_queue.get_nowait()

                c = data[0]
                qty = data[1]
                
                trades.append(c)

                counter+= qty # last trade id - first trade id

            if counter>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                trades_np = np.asarray(trades)
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} volume sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"Num of aggTrades: {trades_np.size}\nVolume of trades: {counter}\nMean price of trades: {trades_np.sum()/trades_np.size}")
                counter=0
                trades = []


        conn_queue.close()


    

    

        
        


        
        
        
        