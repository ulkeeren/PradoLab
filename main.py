import multiprocessing as mp
import numpy as np
from multiprocessing.managers import SyncManager
from multiprocessing.shared_memory import SharedMemory

from MarketListener.marketListener import MarketListener
from BarSamplers.barSamplers import BaseSampler, DollarSampler, VolumeSampler

samplers = []

def declareQueues(symbols:list):
    connection_dict = {}
    shm_dict = {}


    for s in symbols:

        lock = manager.Lock()
        write_index = manager.Value("I",0)
        condition = manager.Condition(lock=lock)
        shm = SharedMemory(create=True,size=size)

        all_conn_shm = [shm.name,write_index,condition]
        connection_dict[s] = all_conn_shm
        shm_dict[s] = shm
        
    return connection_dict, shm_dict

def startSamplers():
    for sampler in samplers:
        sampler.start()

def stopSamplers(timeout=0):
    for sampler in samplers:
        sampler.join(timeout)


if __name__ == "__main__":

    symbols = ["btcusdt", "ethusdt", "bnbusdt","ltcusdt"]
    
    arr_size = 500
    arr = np.ndarray(shape=(arr_size,7),dtype=np.float64)

    manager = mp.Manager()
    conn_dict,shm_dict = declareShms(symbols=symbols,size=arr.nbytes,manager=manager)
    
    market_listener = MarketListener(symbols=symbols,shared_arr_size=500)
    #samplerStopper = mp.Event()

    dollarSampler = DollarSampler(symbols=symbols)
    volumeSampler = VolumeSampler(symbols=symbols)
    baseSampler = BaseSampler(symbols=symbols)

    listenProcess = mp.Process(target=market_listener.run,args=[conn_dict])

    samplers.append(mp.Process(target=dollarSampler.run,args=[conn_dict,sampling_dict,samplerStopper],name="DollarSampler"))
    #samplers.append(mp.Process(target=volumeSampler.run,args=[conn_dict,sampling_dict,samplerStopper],name="VolumeSampler"))
    #samplers.append(mp.Process(target=baseSampler.run,args=[conn_dict,sampling_dict,samplerStopper],name="BaseSampler"))

    listenProcess.start()
    #startSamplers()
    
    try:
        while listenProcess.is_alive():
            # listenProcess.join(timeout=1)
            # stopSamplers(timeout=1)
            pass

    except KeyboardInterrupt:
        print("KeyboardInterrupt handled in Main Process, joining listenProcess")
        listenProcess.join()

        print("KeyboardInterrupt handled in Main Process, joining sampler processes")
        samplerStopper.set()
        stopSamplers()
        stopSamplers()
