import asyncio
import json
from websockets.asyncio.client import connect
from multiprocessing import shared_memory, Queue
import numpy as np

#TODO: Adjust this function according to the guide in listening multiple streams
def define_endpoints(symbol):
    return f"wss://fstream.binance.com/ws/{symbol}@aggTrade"

def process_message(incoming_msg):
    loaded_msg = np.array(list(json.loads(incoming_msg).values())[3:], dtype=object)
    loaded_msg[2:6] = loaded_msg[2:6].astype(np.float32)
    return loaded_msg


class MarketListener:
    def __init__(self,symbol,queue:Queue):
        self.endpoint = define_endpoints(symbol)
        self._stream = None
        self.queue = queue
    
    async def listen(self):
        async with connect(uri=self.endpoint,ping_interval=240) as market_stream:
            self._stream = market_stream
            try:
                async for msg in market_stream:
                    self.queue.put_nowait(process_message(msg))
                    
            except asyncio.CancelledError:
                print("Listener Cancelled, Closing Websocket Connection")
                await market_stream.close()

    async def run(self):
        asyncio.run(self.listen())
        














