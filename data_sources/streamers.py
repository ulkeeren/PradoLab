import websocket
import pandas as pd
import asyncio
import json
import ast


class AggTradeStreamerBase:
    def __init__(self,symbol):
        self.symbol_=symbol
        self.endpoint_ = f"wss://fstream.binance.com/ws/{symbol}@aggTrade"
        self.trades_df_ = pd.DataFrame(columns=['e', 'E', 'a', 's', 'p', 'q', 'f', 'l', 'T', 'm'])

        def process_msg(message):
            message_json = json.loads(message)
            self.trades_df_ = pd.concat([self.trades_df_, pd.DataFrame([message_json])])
            #print(message_json)
            return message_json


        def on_open(ws):
            print("Connection Started")

        def on_close(ws):
            print("Connection Closed")
            self.exportCsv()
            print("Csv Saved")

        def on_message(ws,message):
            msg = process_msg(message)
            print(msg)
            
        def on_error(ws,error):
            print("Error ",error)

        self.websocket = websocket.WebSocketApp(self.endpoint_,on_open=on_open,on_message=on_message,on_error=on_error,on_close=on_close)

    def getSocket(self):
        return self.websocket

    def exportCsv(self):
        self.trades_df_.to_csv(fr"{self.symbol_}-agg-trade.csv")

    def listen(self):
        try:
            self.websocket.run_forever()
        except KeyboardInterrupt:
            self.websocket.on_close()

class PostgresStreamer(AggTradeStreamerBase):
    def __init__(self, symbol):
        pass

streamer = AggTradeStreamerBase("btcusdt")
streamer.listen()

