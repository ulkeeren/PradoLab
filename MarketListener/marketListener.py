import asyncio
import json
from websockets.asyncio.client import connect
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.synchronize import Lock, Condition
from multiprocessing.sharedctypes import Synchronized
from queue import Queue
import numpy as np

def process_message(incoming_msg):
    loaded_msg = np.array(list(json.loads(incoming_msg)["data"].values())[3:], dtype=object)
    loaded_msg[6] = 1 if loaded_msg[6] == True else 0
    loaded_msg[1:] = loaded_msg[1:].astype(np.float64)

    return loaded_msg



class MarketListener:
    def __init__(self,symbols:list=["btcusdt","ethusdt"], shared_array_size: int = 500):
        self.symbols = symbols
        #self.shared_array_size = shared_array_size
        self.endpoint = self.registerEndpoints()
        #self.shared_trade_array_dict = self.createSharedMems()


    def registerEndpoints(self):
        if len(self.symbols) == 1:
            return f"wss://fstream.binance.com/ws/{self.symbols[0]}@aggTrade"
        
        else:
            endpoint = "wss://fstream.binance.com/stream?streams="
            for s in self.symbols:
                endpoint+=f"{s}@aggTrade/"

            return endpoint[:-1]
        
    # def createSharedMems(self):
    #     shared_array_dict = {}

    #     for symbol in self.symbols:
    #         array_init = np.zeros((self.shared_array_size,6),dtype=np.float64)
    #         shared_trade_memory = SharedMemory(name=f"{symbol}",size=array_init.nbytes,create=True)
    #         shared_array_dict[symbol] = np.ndarray((self.shared_array_size,6),dtype=np.float64,buffer=shared_trade_memory.buf)

    #     return shared_array_dict
    
    def process_message_for_shm(self,msg):
        loaded_msg = np.array(list(json.loads(msg)["data"].values())[3:], dtype=object)
        loaded_msg[6] = 1 if loaded_msg[6] == True else 0
        loaded_msg[1:] = loaded_msg[1:].astype(np.float64)

        return loaded_msg

    
    async def listen(self,connection_dict:dict):
        # connection_dict is of pairs {symbol_name: corresponding mp.Queue}
        async with connect(uri=self.endpoint,ping_interval=240) as market_stream:
            try:
                async for msg in market_stream:
                    constructed_msg = process_message(msg)
                    connection_dict[constructed_msg[0].lower()].put_nowait(constructed_msg[1:])
                    
            except asyncio.CancelledError:
                print("Listener Cancelled, Closing Websocket Connection")
                await market_stream.close()

    # async def write_to_shm(self,write_index=Synchronized,lock=Lock,condition=Condition):
    
    #     async with connect(uri=self.endpoint,ping_interval=240) as market_stream:
    #         try:
    #             async for msg in market_stream:
    #                 constructed_msg = self.process_message_for_shm(msg)
                    
    #                 with condition:
    #                     self.shared_trade_array_dict[constructed_msg[0].lower()][write_index % self.shared_array_size] = constructed_msg[1:]
    #                     write_index += 1
    #                     condition.notify_all()
                        
                    
    #         except asyncio.CancelledError:
    #             print("Listener Cancelled, Closing Websocket Connection")
    #             await market_stream.close()

    def run(self,connection_dict:dict):
        try:
            asyncio.run(self.listen(connection_dict))
        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Listener Process...")
        finally:
            exit()
    
    # def run_with_shm(self):
    #     try:
    #         asyncio.run(self.listen())
    #     except KeyboardInterrupt:
    #         print("KeyboardInterrupt caught in Listener Process...")
    #     finally:
    #         exit()





        














