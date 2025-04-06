import asyncio
import json
import os

import pandas as pd
import websocket

from data_sources.Processors.BarSampler import TickSampler


# noinspection PyUnusedLocal,PyMethodMayBeStatic
class AggTradeStreamerBase:
    def __init__(self,symbol):
        self.path_ = os.path.curdir
        self.symbol_=symbol
        self.endpoint_ = f"wss://fstream.binance.com/ws/{symbol}@aggTrade"
        self.trades_df_ = pd.DataFrame(columns=['e', 'E', 'a', 's', 'p', 'q', 'f', 'l', 'T', 'm'])
        self.websocket = websocket.WebSocketApp(self.endpoint_,on_open=self.on_open,on_message=self.on_message,on_error=self.on_error,on_close=self.on_close)
        self.processor_ = TickSampler(500)

    ##########################################################################
    # Websocket Methods
    def on_open(self,ws):
        print("Connection Started")
        asyncio.run(self.processor_.start())

    def on_close(self,ws, *args):
        print("Connection Closed")
        self.processor_.export_bars()

    def on_message(self,ws, message):
        # TODO: process these separately to form tick/dollar/volume bars
        # TODO: and then information driven bars
        asyncio.run(self.processor_.submit(json.loads(message)))


    def on_error(self,ws, error):
        if type(error) != KeyboardInterrupt:
            print("Error ", type(error), error)

    def exportCsv(self):
        self.trades_df_.to_csv(os.path.join(self.path_,f"{self.symbol_}.csv") )

    def listen(self):
        self.websocket.run_forever()

    ##########################################################################
    # Tick/Dollar/Volume Bars


