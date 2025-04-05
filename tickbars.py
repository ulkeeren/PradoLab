import numpy as np
import pandas as pd
import websocket
import asyncio

class TickBars:
    def __init__(self, symbol, expected_ticks):
        self.symbol_ = symbol
        self.expected_ticks_ = expected_ticks
        self.endpoint_ = f"wss://fstream.binance.com/ws/{symbol}@aggTrade"
    
    def create_websocket(self):
        def on_open(ws):
            print("Connection Started")

        def on_close(ws):
            print("Connection Closed")

        def on_message(ws,message):
            print(message)

        def on_error(ws,error):
            print("Error",error)

        self.websocket_ = websocket.WebSocketApp(self.endpoint_,on_open=on_open,on_message=on_message,on_error=on_error,on_close=on_close)
    
    def getWebsocket(self):
        return self.websocket_


t = TickBars("BTCUSDT",500)
t.create_websocket()
ws = t.getWebsocket()
ws.run_forever()