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
    def work(self,conn_queue:mp.Queue,sampling_queue:mp.Queue,process_stop:mp.Event,threshold=500): # type: ignore
        #TODO: Change here to fork another thread with target as sample()

        o = 0
        h = -np.inf
        l = np.inf
        c = 0

        counter = 0

        while not process_stop.is_set():

            if not conn_queue.empty():
                data = conn_queue.get_nowait()
                c = data[0]

                if o == 0:
                    o = c

                elif l>=c:
                    l = c

                elif h <= c:
                    h = c

                counter+= 1 + data[3] - data[2] # last trade id - first trade id

            if counter>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} sampled a bar: \nOpen: {o}\nHigh: {h}\nLow: {l}\nClose: {c}")
                counter=0
                o = 0
                h = 0
                l = np.inf
                c = 0

        
        conn_queue.close()

class DollarSampler(BaseSampler):
    def work(self, conn_queue, sampling_queue, process_stop, threshold=50000):
        #TODO: Change here to fork another thread with target as sample()

        o = 0
        h = -np.inf
        l = np.inf
        c = 0

        counter = 0

        while not process_stop.is_set():

            if not conn_queue.empty():
                data = conn_queue.get_nowait()
                c = data[0]
                qty = data[1]

                if o == 0:
                    o = c

                elif l>=c:
                    l = c

                elif h <= c:
                    h = c

                counter+= c*qty # last trade id - first trade id

            if counter>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} dollar sampler sampled a bar: \nOpen: {o}\nHigh: {h}\nLow: {l}\nClose: {c}")
                counter=0
                o = 0
                h = 0
                l = np.inf
                c = 0

        
        conn_queue.close()

class VolumeSampler(BaseSampler):
    def work(self, conn_queue, sampling_queue, process_stop, threshold=50):
        #TODO: Change here to fork another thread with target as sample()

        o = 0
        h = -np.inf
        l = np.inf
        c = 0

        counter = 0

        while not process_stop.is_set():

            if not conn_queue.empty():
                data = conn_queue.get_nowait()
                c = data[0]
                qty = data[1]

                if o == 0:
                    o = c

                elif l>=c:
                    l = c

                elif h <= c:
                    h = c

                counter+= qty # last trade id - first trade id

            if counter>=threshold:
                #TODO: when Timescale side is complete, uncomment this line and use the sampled bar on that side
                #sampling_queue.put_nowait([o,h,l,c])
                print(f"\n{threading.current_thread().name} sampled a bar: \nOpen: {o}\nHigh: {h}\nLow: {l}\nClose: {c}")
                counter=0
                o = 0
                h = 0
                l = np.inf
                c = 0

        
        conn_queue.close()


    

    

        
        


        
        
        
        