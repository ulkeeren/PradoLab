import numpy as np
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from shmListener import MarketListener
from shmSamplers import BaseSampler

samplers = []

def startSamplers():
    for sampler in samplers:
        sampler.start()

def stopSamplers(timeout=0):
    for sampler in samplers:
        sampler.join(timeout)

def createShms(symbols):
    ref_ndarray = np.ndarray((500,6),dtype=np.float64)
    shm_dict = {}
    for symbol in symbols:
        shared_counter = mp.Value("I",0,lock=True)
        shm = SharedMemory(create=True,size=ref_ndarray.nbytes)
        shm_dict[symbol] = [shm.name,shared_counter] 

    return shm_dict

if __name__ == "__main__":
    mp.freeze_support()
    symbols = ["btcusdt", "ethusdt", "bnbusdt","ltcusdt"]

    ref_ndarray = np.ndarray((500,6),dtype=np.float64)
    shm_dict = {}
    shm_handles = []
    for symbol in symbols:
        shared_counter = mp.Value("I",0)
        shm = SharedMemory(create=True,size=ref_ndarray.nbytes)
        shm_dict[symbol] = [shm,shared_counter] 
        shm_handles.append(shm)
    
    market_listener = MarketListener(symbols)
    samplerStopper = mp.Event()
    baseSampler = BaseSampler(shm_dict)

    listenProcess = mp.Process(target=market_listener.run,args=[shm_dict])
    listenProcess.start()

    # baseSamplerProcess = mp.Process(target=baseSampler.run,args=[shm_dict,samplerStopper])
    # baseSamplerProcess.start()

    try:
        while listenProcess.is_alive():
            listenProcess.join(timeout=5)

    except KeyboardInterrupt:
        print("KeyboardInterrupt handled in Main Process, joining listenProcess")
        listenProcess.join()
        #baseSamplerProcess.join()
    for shm in shm_handles:
        shm.close()
    print("listen exitcode: ",listenProcess.exitcode)





