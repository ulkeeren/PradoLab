import multiprocessing as mp
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
import queue
import threading
import numpy as np

#TODO: Write a bar sampling duration column too

class BaseSampler: #BaseSampler is implemented as TickBarSampler

    def __init__(self, symbols:list,shared_array_size:int):
        self.shared_array_size = shared_array_size
        self.symbols = symbols
        self.thread_dict = {} # {symbol:{threadName: symbolThread,threshold:int}}
        self.indexing_queue = mp.Queue()

    def run(self,conn_dict:dict,process_stop = mp.Event):
        for s in self.symbols:
            work_thread = threading.Thread(target=self.work,name=s,args=[conn_dict[s],process_stop])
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
    def work(self,conn_list:list,process_stop:Event,threshold=1000): 

        #conn_list = [SharedMemory,write_index,condition]

        symbol = threading.current_thread().name
        read_index = 0
        shm = SharedMemory(name = conn_list[0],create=False)
        write_index = conn_list[1]
        condition = conn_list[2]
        shared_trade_array = np.ndarray(shape=(self.shared_array_size,7),dtype=np.float64,buffer=shm.buf)

        trades = []
        counter = 0
        barQty = 0

        while not process_stop.is_set():
            #data[0] is the price
            #data[1] is the quantity
            with condition:
                condition.wait()

                while read_index < write_index.value:
                    data = shared_trade_array[read_index % self.shared_array_size]
                    c = data[0]
                    qty = data[1]
                    trades.append(c)
                    barQty+=qty
                    counter+= 1 + data[3] - data[2] # last trade id - first trade id
                    read_index+=1


            if counter>=threshold:
                trades_np = np.asarray(trades,dtype=np.float64)
                print(f"\n{symbol} TickBar sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"Num of aggTrades: {trades_np.size}\nNum of actual trades: {counter}\nVolume of trades: {barQty}\nMean price of trades: {trades_np.sum()/trades_np.size}")

                barQty=0
                counter=0
                trades = []
    


class DollarSampler(BaseSampler):
    def work(self, conn_list:list, sampling_queue, process_stop, threshold=120000):

        bar_negative_quantity = 0
        bar_positive_quantity = 0

        bar_negative_counter = 0
        bar_positive_counter = 0
        
        trades = []

        while not process_stop.is_set():
            if not conn_list.empty():
                data = conn_list.get_nowait()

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

            if bar_positive_counter + bar_negative_counter>=threshold:
                trades_np = np.asarray(trades)
                print(f"\n{threading.current_thread().name} dollar sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"\nNum of aggTrades: {trades_np.size}\n-------Volume--------\nVolume of sellside trades: {bar_negative_quantity}\nVolume of buyside trades: {bar_positive_quantity}\nNet Volume: {abs(bar_positive_quantity-bar_negative_quantity)}\n------Dollar--------\nMean price of trades: {trades_np.sum()/trades_np.size}\nTotal Dollar Trade: {(bar_positive_counter+bar_negative_counter)}\nBuyside Dollars: {bar_positive_counter}\nSellside Dollars: {bar_negative_counter}\n\n\n")
                trades = []
                bar_negative_counter = 0
                bar_positive_counter = 0

                bar_negative_quantity= 0
                bar_positive_quantity= 0

        conn_list.close()

class VolumeSampler(BaseSampler):
    def work(self, conn_list, sampling_queue, process_stop, threshold=500):

        counter = 0
        trades = []

        while not process_stop.is_set():
            if not conn_list.empty():
                data = conn_list.get_nowait()

                c = data[0]
                qty = data[1]
                
                trades.append(c)

                counter+= qty # last trade id - first trade id

            if counter>=threshold:
                trades_np = np.asarray(trades)
                print(f"\n{threading.current_thread().name} volume sampler sampled a bar: \nOpen: {trades_np[0]}\nHigh: {trades_np.max()}\nLow: {trades_np.min()}\nClose: {trades_np[-1]}")
                print(f"Num of aggTrades: {trades_np.size}\nVolume of trades: {counter}\nMean price of trades: {trades_np.sum()/trades_np.size}")
                counter=0
                trades = []


        conn_list.close()


    

    

        
        


        
        
        
        