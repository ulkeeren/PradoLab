import multiprocessing as mp
from MarketListener.marketListener import MarketListener
from BarSamplers.barSamplers import BaseSampler
import asyncio


if __name__ == "__main__":
    symbols = ["btcusdt", "ethusdt", "bnbusdt"]
    listenerStopper = mp.Event()
    market_listener = MarketListener(symbols)
    connection_dict = market_listener.connection_dictionary

    listenProcess = mp.Process(target=market_listener.run)
    
    listenProcess.start()
    try:
        while listenProcess.is_alive():
            listenProcess.join(timeout=1)
    except KeyboardInterrupt:
        print("KeyboardInterrupt handled in Main Process, joining listenProcess")
        listenProcess.join()
    # try:
    #     while listenProcess.is_alive():
    #         pass

    # except KeyboardInterrupt:
    #     listenerStopper.set()
    #     listenProcess.join()