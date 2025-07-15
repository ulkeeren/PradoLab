import multiprocessing as mp
import queue
import threading

class BaseSampler: #BaseSampler is implemented as TickBarSampler
    # All the samplers are designed to launch a new thread to process upon a new subscribers arrival (AggregateTradeData)
    # 
    # Impelement a queue.Queue for all processes to signal if they are alive or not to determine whether to join that thread or not  
    def __init__(self, symbols:list):
        self.symbols = symbols
        self.thread_dict = {} # {symbol:{threadName: symbolThread,threshold:int}}

    def run(self,conn_dict:dict,sampling_dict:dict,process_stop = mp.Event):
        for s in self.symbols:
            sampling_thread = threading.Thread(target=self.work,name=s,args=[conn_dict[s],sampling_dict[s],process_stop])
            self.thread_dict[s] = sampling_thread
            sampling_thread.start()
        
        try:
            process_stop.wait()

        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Sampler Process...")
        
        finally:
            for thread in self.thread_dict.values():
                thread.join()
    
        
        
        # kill_threads = False
        # try:
        #     while not kill_threads:
        #         for signal in self.alive_threads:
        #             if signal.is_set():
        #                 kill_threads = True
        
        #     for thread in self.thread_dict.values():
        #         thread.join()

        # except KeyboardInterrupt:
        #     for thread in self.thread_dict.values():
        #         thread.join()




    # Override this function without changing parameters in order to implement other sampling methods
    def work(self,conn_queue:mp.Queue,sampling_queue:mp.Queue,process_stop:mp.Event):
        while not process_stop.is_set():
            if not conn_queue.empty():
                print(conn_queue.get_nowait(), threading.current_thread().name)
            
        


        
        
        
        