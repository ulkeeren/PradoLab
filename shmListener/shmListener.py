import asyncio
import json
from websockets.asyncio.client import connect
from multiprocessing.shared_memory import SharedMemory
from operator import itemgetter
import numpy as np

def process_message(incoming_msg):
    parsed_msg = json.loads(incoming_msg)["data"]
    loaded_msg = np.array(itemgetter("s","p","q","f","l","T","m")(parsed_msg), dtype=object)
    loaded_msg[1:6] = loaded_msg[1:6].astype(np.float32)
    return loaded_msg
        

class MarketListener:
    def __init__(self,symbols:list):
        self.symbols = symbols
        self.endpoint = self.register_endpoints()
        self.shm_handles = []

    def _createShmArrays(self,shm_name_dict:dict):
        temp_dict = {}
        for symbol in self.symbols:
            temp_shm = SharedMemory(create=False,name=shm_name_dict[symbol][0].name)
            temp_dict[symbol] = [np.ndarray((500,6),dtype=np.float64,buffer=temp_shm.buf),shm_name_dict[symbol][1]]
            self.shm_handles.append(temp_shm)

        print("Shared symbol array created successfully")
        return temp_dict

    def _printShmNames(self):
        for shm in self.shm_handles:
            print("Created shm with name (listener side): ", shm.name)

    def register_endpoints(self):
        if len(self.symbols) == 1:
            return f"wss://fstream.binance.com/ws/{self.symbols[0]}@aggTrade"

        else:
            endpoint = "wss://fstream.binance.com/stream?streams="
            for s in self.symbols:
                endpoint+=f"{s}@aggTrade/"

            return endpoint[:-1]
        
    def indexMessage(self,constructed_msg):
        try:
            symbol = constructed_msg[0].lower()
            symbol_array = self.symbol_array_dict[symbol][0]
            shared_array_idx = self.symbol_array_dict[symbol][1]
            symbol_array[shared_array_idx.value % 500] = constructed_msg[1:]
            self.symbol_array_dict[symbol][1].value += 1
        except Exception as e:
            print("This occured: ",e,flush=True)

    async def listen(self):
        # shm_dict is of pairs {symbol_name: corresponding shm name}
        print("In MarketListener.listen()")
        async with connect(uri=self.endpoint,ping_interval=240) as market_stream:
            print("Connected to ws")
            try:
                print("Getting into message receiving loop...")
                async for msg in market_stream:
                    constructed_msg = process_message(msg)
                    self.indexMessage(constructed_msg)

            except asyncio.CancelledError:
                print("Listener Cancelled, Closing Websocket Connection",flush=True)
            except Exception as e:
                print(f"An exception occured: {e}",flush=True)

            await market_stream.close()


    def run(self,shm_name_dict:dict):
        self.symbol_array_dict = self._createShmArrays(shm_name_dict=shm_name_dict)
        self._printShmNames()
        try:
            print("Getting into MarketListener.listen()")
            asyncio.run(self.listen(),debug=True)

        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Listener Process...",flush=True)
        
        except Exception as e:
            print("Exception happened in run()",e,flush=True)


















