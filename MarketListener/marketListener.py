import asyncio
import json
from websockets.asyncio.client import connect
from multiprocessing import Queue
import numpy as np

def process_message(incoming_msg):
    loaded_msg = np.array(list(json.loads(incoming_msg).values())[3:], dtype=object)
    loaded_msg[2:6] = loaded_msg[2:6].astype(np.float32)
    return loaded_msg


class MarketListener:
    def __init__(self,symbols:list):
        self.symbols = symbols
        self.connection_dictionary = {} # is of pairs {symbol_name: corresponding mp.Queue}
        self.endpoint = self.register_endpoints()

    def register_endpoints(self):
        if len(self.symbols) == 1:
            new_connection_queue = Queue()
            self.connection_dictionary[self.symbols[0]] = new_connection_queue
            return f"wss://fstream.binance.com/ws/{self.symbols[0]}@aggTrade"
        
        else:
            endpoint = "wss://fstream.binance.com/stream?streams="
            for s in self.symbols:
                new_connection_queue = Queue()
                self.connection_dictionary[s] = new_connection_queue
                endpoint+=f"{s}@aggTrade/"

            return endpoint[:-1]
    
    async def listen(self):
        
        async with connect(uri=self.endpoint,ping_interval=240) as market_stream:
            try:
                async for msg in market_stream:
                    #constructed_msg = process_message(msg)
                    #self.connection_dictionary[constructed_msg[0]].put_nowait(constructed_msg[1:])
                    print(msg)
                    
            except asyncio.CancelledError:
                print("Listener Cancelled, Closing Websocket Connection")
                await market_stream.close()

    def run(self):
        asyncio.run(self.listen())

# market_listener = MarketListener(["btcusdt","ethusdt","bnbusdt"])
# try:
#     asyncio.run(market_listener.listen())
# except KeyboardInterrupt:
#     print("Closing Connection")
#     if market_listener._stream is not None:
#         asyncio.run(market_listener._stream.close())



        














