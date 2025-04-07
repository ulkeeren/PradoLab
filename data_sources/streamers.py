import asyncio
import json
from pathlib import Path
import pandas as pd
import websocket

from data_sources.Processors.BarSampler import TickSampler


# noinspection PyUnusedLocal,PyMethodMayBeStatic
class AggTradeStreamerBase:
    def __init__(self,symbol):
        self.parent_path_ = Path(__file__).resolve().parent
        self.symbol_=symbol
        self.endpoint_ = f"wss://fstream.binance.com/ws/{symbol}@aggTrade"
        self.trades_df_ = pd.DataFrame(columns=['e', 'E', 'a', 's', 'p', 'q', 'f', 'l', 'T', 'm'])
        self.websocket = websocket.WebSocketApp(self.endpoint_,on_open=self.on_open,on_message=self.on_message,on_error=self.on_error,on_close=self.on_close)
        self.processor_ = TickSampler(500)

    ##########################################################################
    # Websocket Methods
    def on_open(self,ws):
        print("Connection Started")
        #TODO: await this
        self.processor_.start()

    def on_close(self,ws, *args):
        #TODO: await this
        self.processor_.stop()
        print("Connection Closed")
        self.exportCsv()

    def on_message(self,ws, message):
        # TODO: process these separately to form tick/dollar/volume bars
        # TODO: and then information driven bars
        processed_msg = json.loads(message)
        self.trades_df_ = pd.concat([self.trades_df_,pd.DataFrame([processed_msg])], ignore_index=True)

        #TODO: await this
        self.processor_.submit(processed_msg)

    def on_error(self,ws, error):
        if type(error) != KeyboardInterrupt:
            print("Error ", type(error), error)

    def exportCsv(self):
        assert(self.parent_path_.exists())

        export_path = self.parent_path_ / "data"/ f"{self.symbol_}_ticks" / f"{self.symbol_}.csv"
        self.trades_df_.to_csv(export_path)

        export_path = self.parent_path_ / "data"/ f"{self.symbol_}_tickBars" / f"{self.symbol_}.csv"
        #TODO: await this
        self.processor_.export_bars(export_path)

    def listen(self):
        self.websocket.run_forever()

    ##########################################################################
    # Tick/Dollar/Volume Bars


