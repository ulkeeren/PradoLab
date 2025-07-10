import asyncio
from websockets.asyncio.client import connect


def signal_handler():
    for task in asyncio.all_tasks():
        task.cancel()

#TODO: Adjust this function according to the guide in listening multiple streams
def define_endpoints(symbol):
    return f"wss://fstream.binance.com/ws/{symbol}@aggTrade"

class MarketListener:
    def __init__(self,symbol):
        self.endpoint = define_endpoints(symbol)
        self._stream = None

    async def listen(self):
        async with connect(self.endpoint) as market_stream:
            self._stream = market_stream
            try:
                async for msg in market_stream:
                    print(msg)
            except asyncio.CancelledError:
                print("Listner Cancelled, Closing Websocket Connection")
                await market_stream.close()
                

btc_listener = MarketListener("btcusdt")
asyncio.run(btc_listener.listen())











