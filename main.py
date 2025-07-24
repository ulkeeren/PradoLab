import multiprocessing as mp
from MarketListener.marketListener import MarketListener
from BarSamplers.barSamplers import BaseSampler, DollarSampler, VolumeSampler

samplers = []

def declareQueues(symbols:list):
    connection_dict = {}
    sampling_dict = {}

    for s in symbols:
        all_conn_queue = mp.Queue()
        all_sampling_queue = mp.Queue()

        connection_dict[s] = all_conn_queue
        sampling_dict[s] = all_sampling_queue

    return connection_dict,sampling_dict

def startSamplers():
    for sampler in samplers:
        sampler.start()

def stopSamplers(timeout=0):
    for sampler in samplers:
        sampler.join(timeout)


if __name__ == "__main__":
    symbols = ["btcusdt", "ethusdt", "bnbusdt","ltcusdt"]
    conn_dict,sampling_dict = declareQueues(symbols)
    
    market_listener = MarketListener(symbols=symbols)

    samplerStopper = mp.Event()

    dollarSampler = DollarSampler(symbols=symbols)
    volumeSampler = VolumeSampler(symbols=symbols)
    baseSampler = BaseSampler(symbols=symbols)

    listenProcess = mp.Process(target=market_listener.run,args=[conn_dict])

    samplers.append(mp.Process(target=dollarSampler.run,args=[conn_dict,sampling_dict,samplerStopper],name="DollarSampler"))
    #samplers.append(mp.Process(target=volumeSampler.run,args=[conn_dict,sampling_dict,samplerStopper],name="VolumeSampler"))
    #samplers.append(mp.Process(target=baseSampler.run,args=[conn_dict,sampling_dict,samplerStopper],name="BaseSampler"))

    listenProcess.start()
    startSamplers()
    
    try:
        while listenProcess.is_alive():
            listenProcess.join(timeout=1)
            stopSamplers(timeout=1)

    except KeyboardInterrupt:
        print("KeyboardInterrupt handled in Main Process, joining listenProcess")
        listenProcess.join()

        print("KeyboardInterrupt handled in Main Process, joining sampler processes")
        samplerStopper.set()
        stopSamplers()
        stopSamplers()
