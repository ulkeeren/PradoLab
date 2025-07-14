import multiprocessing as mp
import queue
import threading

#TODO: Make all samplers a publisher, 

class SamplerManager:
    def __init__(self,queue:mp.Queue):
        self.queue = queue
        # active_samplers dictionary is of "symbol":{"sampler":{"threadObject":threadObject,"queue":Queue,"sampler_object":BarSampler}} pairs
        self.active_samplers = dict({}) 
        


    def generate_samplers(self,symbol:str,sampler_type:str,*args,**kwargs):
        # sampler_symbol is the symbol which the sampler will generate bars
        # sampler_type is the type of the bar which the sampler will generate

        try:
            self.active_samplers[f"{symbol}"][f"{sampler_type}"]    

        except KeyError:
            # new_Sampler is the newly created bar sampler which we will use its work method while multithreading
            new_sampler = eval(sampler_type)(**kwargs)
            new_thread = threading.Thread(target=new_sampler.work)
            self.active_samplers[{f"{symbol}"}][f"{sampler_type}"] = {"threadObject":new_thread,"queue":queue.Queue(8**128),"sampler_object":new_sampler}

        

#TODO: SamplerFactory yaz 

class BaseSampler:
    def __init__(self, queue:queue.Queue,threshold=50):
        self.queue = queue
        self.msg_counter = 0
        self.running = True

    # Override this
    def work(self):
        pass
    
    # Override this 
    def sample(self):
        pass
    
class TickBarSampler(BaseSampler):
    def work(self):
        while self.running:
            try:
                self.queue.get_nowait()
                   
            except:
                pass



