import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import queue
import threading
import numpy as np

#TODO: Write a substitute function for each work()

class BaseSampler: #BaseSampler is implemented as TickBarSampler

    # All the samplers are designed to launch a new thread to process upon a new subscribers arrival (AggregateTradeData)

    def __init__(self, symbols:list):
        self.symbols = symbols
        self.thread_dict = {} # {symbol:{threadName: symbolThread,threshold:int}}
        self.indexing_queue = mp.Queue()
        self.shm_handles = []

    def _createShmArrays(self,shm_dict:dict):
        temp_dict = {}
        for symbol in self.symbols:
            temp_shm = SharedMemory(create=False,name=shm_dict[symbol][0].name)
            temp_dict[symbol] = [np.ndarray((500,6),dtype=np.float64,buffer=temp_shm.buf),shm_dict[symbol][1]]
            self.shm_handles.append(temp_shm)
        print("Shared symbol arrays created successfully in sampler")

        return temp_dict

    def run(self,shm_dict:dict,process_stop = mp.Event):
        self._shared_array_dict = self._createShmArrays(shm_dict)
        for s in self.symbols:
            work_thread = threading.Thread(target=self.work,name=s,args=[self._shared_array_dict[s],process_stop])
            self.thread_dict[s] = work_thread
            work_thread.start()
        
        try:
            process_stop.wait()

        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Sampler Process...")

        for thread in self.thread_dict.values():
            thread.join()

    
    # Override this function without changing parameters in order to implement other sampling methods
    def work(self,shm_list:list,process_stop:mp.Event,threshold=1000): # type: ignore
        #TODO: Change here to fork another thread with target as sample()

        trades = []
        counter = 0
        barQty = 0

        local_index = 0

        while not process_stop.is_set():

            if local_index < shm_list[1].value:
                #TODO: Data received:  [0. 0. 0. 0. 0. 0.], listener is not writing properly
                #print("Data received: ",shm_list[0][local_index % 500])

                
                data = shm_list[0][local_index % 500]
                c = data[0]
                qty = data[1]
                trades.append(c)
                barQty+=qty
                counter+= 1 + data[3] - data[2] # last trade id - first trade id
                local_index += 1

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

        
        shm_list[0].unlink()
    


class DollarSampler(BaseSampler):
    def work(self, conn_queue, sampling_queue, process_stop, threshold=50000):
        #TODO: Change here to fork another thread with target as sample()

        bar_negative_quantity = 0
        bar_positive_quantity = 0

        bar_negative_counter = 0
        bar_positive_counter = 0
        
        trades = []

        while not process_stop.is_set():
            if not conn_queue.empty():
                data = conn_queue.get_nowait()

                c = data[0]
                qty = data[1]
                is_market_maker = data[5]

                trades.append(c)

                if is_market_maker:
                    bar_negative_quantity+=qty
                    bar_negative_counter += c*qty
                else:
                    bar_positive_quantity+=qty
                    bar_positive_counter += c*qty

            if bar_positive_counter>=threshold or bar_negative_quantity>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                trades_np = np.asarray(trades)
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} dollar sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"\nNum of aggTrades: {trades_np.size}\n-------Volume--------\nVolume of sellside trades: {bar_negative_quantity}\nVolume of buyside trades: {bar_positive_quantity}\nNet Volume: {abs(bar_positive_quantity-bar_negative_quantity)}\n------Dollar--------\nMean price of trades: {trades_np.sum()/trades_np.size}\nTotal Dollar Trade: {trades_np.sum()*(bar_positive_quantity+bar_negative_quantity)}\nBuyside Dollars: {bar_positive_counter}\nSellside Dollars: {bar_negative_counter}\n\n\n")
                trades = []
                bar_negative_counter = 0
                bar_positive_counter = 0

                bar_negative_quantity= 0
                bar_positive_quantity= 0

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
                trades_np = np.asarray(trades)
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} volume sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"Num of aggTrades: {trades_np.size}\nVolume of trades: {counter}\nMean price of trades: {trades_np.sum()/trades_np.size}")
                counter=0
                trades = []


        conn_queue.close()


    

    

        
        


        
        
        
        