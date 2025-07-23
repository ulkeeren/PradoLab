import asyncio
import json
from websockets.asyncio.client import connect
from multiprocessing import Queue
import numpy as np

def process_message(incoming_msg):
    loaded_msg = np.array(list(json.loads(incoming_msg)["data"].values())[3:], dtype=object)
    loaded_msg[1:6] = loaded_msg[1:6].astype(np.float32)
    return loaded_msg


class MarketListener:
    def __init__(self,symbols:list):
        self.symbols = symbols
        self.endpoint = self.register_endpoints()

    def register_endpoints(self):
        if len(self.symbols) == 1:
            return f"wss://fstream.binance.com/ws/{self.symbols[0]}@aggTrade"
        
        else:
            endpoint = "wss://fstream.binance.com/stream?streams="
            for s in self.symbols:
                endpoint+=f"{s}@aggTrade/"

            return endpoint[:-1]
    
    async def listen(self,connection_dict:dict):
        # connection_dict is of pairs {symbol_name: corresponding mp.Queue}
        async with connect(uri=self.endpoint,ping_interval=240) as market_stream:
            try:
                async for msg in market_stream:
                    constructed_msg = process_message(msg)
                    connection_dict[constructed_msg[0].lower()].put_nowait(constructed_msg[1:])
                    #print("Msg Received")
                    
            except asyncio.CancelledError:
                print("Listener Cancelled, Closing Websocket Connection")
                await market_stream.close()

    def run(self,connection_dict:dict):
        try:
            asyncio.run(self.listen(connection_dict))
        except KeyboardInterrupt:
            print("KeyboardInterrupt caught in Listener Process...")
        finally:
            exit()



        














