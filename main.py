import multiprocessing as mp
from MarketListener.marketListener import MarketListener
from BarSamplers.barSamplers import BaseSampler, DollarSampler, VolumeSampler

def declare_queues(symbols:list):
    connection_dict = {}
    sampling_dict = {}

    for s in symbols:
        all_conn_queue = mp.Queue()
        all_sampling_queue = mp.Queue()

        connection_dict[s] = all_conn_queue
        sampling_dict[s] = all_sampling_queue

    return connection_dict,sampling_dict


if __name__ == "__main__":
    symbols = ["btcusdt", "ethusdt", "bnbusdt","ltcusdt"]
    conn_dict,sampling_dict = declare_queues(symbols)
    
    market_listener = MarketListener(symbols=symbols)

    samplerStopper = mp.Event()
    sampler = DollarSampler(symbols=symbols)

    listenProcess = mp.Process(target=market_listener.run,args=[conn_dict])
    samplerProcess = mp.Process(target=sampler.run,args=[conn_dict,sampling_dict,samplerStopper])

    listenProcess.start()
    samplerProcess.start()
    

    try:
        while listenProcess.is_alive():
            listenProcess.join(timeout=1)
            samplerProcess.join(timeout=1)

    except KeyboardInterrupt:
        print("KeyboardInterrupt handled in Main Process, joining listenProcess")
        listenProcess.join()

        print("KeyboardInterrupt handled in Main Process, joining samplerProcess")
        samplerStopper.set()
        samplerProcess.join()
