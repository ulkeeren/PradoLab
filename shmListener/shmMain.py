import numpy as np
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
from shmListener import MarketListener
from shmSamplers import BaseSampler, VolumeSampler, DollarSampler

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
    base_sampler = BaseSampler(symbols)
    #volume_sampler = VolumeSampler(symbols)
    #dollar_sampler = DollarSampler(symbols)

    listenProcess = mp.Process(target=market_listener.run,args=[shm_dict])
    listenProcess.start()

    samplers.append(mp.Process(target=base_sampler.run,args=[shm_dict,samplerStopper]))
    #samplers.append(mp.Process(target=dollar_sampler.run,args=[shm_dict,samplerStopper]))
    #samplers.append(mp.Process(target=volume_sampler.run,args=[shm_dict,samplerStopper]))
    
    startSamplers()
    
    try:
        while listenProcess.is_alive():
            listenProcess.join()

    except KeyboardInterrupt:
        for shm in shm_handles:
            shm.close()
        samplerStopper.set()
        listenProcess.join()
        stopSamplers()
        print("KeyboardInterrupt handled in Main Process, joined samplers and listener")

    print("listen exitcode: ",listenProcess.exitcode)





