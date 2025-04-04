import websocket
import pandas as pd

class AggTradeStreamerBase:
    def __init__(self,symbol):
        self.symbol_=symbol
        self.endpoint_ = f"wss://fstream.binance.com/ws/{symbol}@aggTrade"

        def on_open(ws):
            print("Connection Started")
        def on_close(ws):
            print("Connection Closed")

        def on_message(ws,message):
            print(message)

        def on_error(ws,error):
            print(error)

        self.websocket = websocket.WebSocketApp(self.endpoint_,on_open=on_open,on_message=on_message,on_error=on_error,on_close=on_close)

        return self.websocket

class PostgresStreamer(AggTradeStreamerBase):
    def __init__(self, symbol):
