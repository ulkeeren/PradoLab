import asyncio
import json
from websockets.asyncio.client import connect
from multiprocessing.shared_memory import SharedMemory
from queue import Queue
import numpy as np

def process_message(incoming_msg):
    loaded_msg = np.array(list(json.loads(incoming_msg)["data"].values())[3:], dtype=object)
    loaded_msg[6] = 1 if loaded_msg[6] == True else 0
    loaded_msg[1:] = loaded_msg[1:].astype(np.float64)

    return loaded_msg

class MarketListener:
    def __init__(self,symbols:list=["btcusdt","ethusdt"], shared_arr_size:int = 500):

        self.symbols = symbols
        self.endpoint = self.registerEndpoints()
        self.shared_arr_size = shared_arr_size
        self.shared_trade_arrs_dict = {}

    def registerEndpoints(self):
        if len(self.symbols) == 1:
            return f"wss://fstream.binance.com/ws/{self.symbols[0]}@aggTrade"
        
        else:
            endpoint = "wss://fstream.binance.com/stream?streams="
            for s in self.symbols:
                endpoint+=f"{s}@aggTrade/"

            return endpoint[:-1]
    
    def generateSharedTradeArrs(self,conn_dict:dict):
        for symbol in conn_dict.keys():
            shm = SharedMemory(name=conn_dict[symbol][0],create=False)
            self.shared_trade_arrs_dict[symbol] = np.ndarray(shape=(self.shared_arr_size,6),dtype=np.float64,buffer=shm.buf)
    
    async def listen(self,connection_dict:dict):
        # connection_dict is of pairs {symbol_name: [SharedMemory,write_index,condition]}
        async with connect(uri=self.endpoint,ping_interval=240) as market_stream:

            try:       
                self.generateSharedTradeArrs(conn_dict=connection_dict)
                async for msg in market_stream:

                    constructed_msg = process_message(msg)
                    symbol = constructed_msg[0].lower()
                    print("Message Processed")
                    
                    #write_index = connection_dict[symbol][1]
                    #condition = connection_dict[symbol][2]
                    
                    with connection_dict[symbol][2]: #with condition
                        self.shared_trade_arrs_dict[symbol][connection_dict[symbol][1].value % self.shared_arr_size] = constructed_msg[1:]
                        print(f"Wrote data to self.shared_trade_arrs_dict[{symbol}][{connection_dict[symbol][1].value % self.shared_arr_size}]: {self.shared_trade_arrs_dict[symbol][connection_dict[symbol][1].value % self.shared_arr_size]}")
                        connection_dict[symbol][1].value += 1
                        connection_dict[symbol][2].notify_all()

                    
            except asyncio.CancelledError:
                print("Listener Cancelled, Closing Websocket Connection")
                await market_stream.close()

            except Exception as e:
                print(e)

    def run(self,connection_dict:dict):
        try:
            asyncio.run(self.listen(connection_dict))
        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Listener Process...")
        except Exception as e:
            print("Exception Occ")
            print(e)






        














