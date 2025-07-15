import multiprocessing as mp
import queue
import threading

class BaseSampler: #BaseSampler is implemented as TickBarSampler
    # All the samplers are designed to launch a new thread to process upon a new subscribers arrival (AggregateTradeData)  
    def __init__(self,connection_dict = {}):
        self.connection_dict = connection_dict 
        self.bar_sampling_dict = connection_dict # self.bar_sampling_dict is of for {"symbol_name" : [threadObject,mp.Queue,output_queue]}
        self.register_new_connections()

    # Override this sampleBars method in each class inheriting BaseSampler 
    def sample_bars(self,conn_queue:mp.Queue,output_queue:queue.Queue,threshold:int):
        while True:
            print(conn_queue.get_nowait())
        

    def register_new_connections(self):
        for symbol,mpQueue in self.connection_dict.items():
            output_queue = queue.Queue()
            new_conn_thread = threading.Thread(target=self.sample_bars,kwargs={"conn_queue":mpQueue,"output_queue":output_queue,"threshold":50},name=f"{symbol}Thread")
            self.bar_sampling_dict[symbol] = [new_conn_thread,mpQueue,output_queue]

    def start_all_threads(self):
        for barThread,_,_ in self.bar_sampling_dict.values():
            barThread.start()

    def terminate_all_threads(self):
        for barThread,_,_ in self.bar_sampling_dict.values():
            barThread.join()     
