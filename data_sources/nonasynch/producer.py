import json
from pathlib import Path
from threading import Event
import pandas as pd
import websocket
from kafka import KafkaProducer

class AggTradeStreamerBase:
    def __init__(self,symbol):
        self.parent_path_ = Path(__file__).resolve().parent
        self.symbol_=symbol
        self.endpoint_ = f"wss://fstream.binance.com/ws/{symbol}@aggTrade"
        self.trades_df_ = pd.DataFrame(columns=['e', 'E', 'a', 's', 'p', 'q', 'f', 'l', 'T', 'm'])
        self.websocket = websocket.WebSocketApp(self.endpoint_,on_open=self._make_on_open(),on_message=self._make_on_message(),on_error=self._make_on_error(),on_close=self._make_on_close())
        self.kafka_producer_ = KafkaProducer(bootstrap_servers='localhost:9092',value_serializer=lambda v: json.dumps(v).encode('utf-8'))
        self.num_partitions_ = 9

        self.stop_event = Event()

    ##########################################################################
    # Websocket Methods
    def _make_on_open(self):
        def on_open(ws):
            print("Connection Started")
            if self.kafka_producer_.bootstrap_connected():
                print("Kafka Producer Connected")
            else:
                print("Kafka Producer Not Connected")
        return on_open

    def _make_on_close(self):
        def on_close(ws, *args):
            self.kafka_producer_.flush()
            self.kafka_producer_.close()
            print("Producer Flushed & Closed")
            print("Connection Closed")
        return on_close

    def _make_on_message(self):
        def on_message(ws, message):
            processed_msg = json.loads(message)

            for partition in range(self.num_partitions_):
                self.kafka_producer_.send(value=processed_msg, topic = "AggTrades", partition=partition)

            self.trades_df_ = pd.concat([self.trades_df_,pd.DataFrame([processed_msg])], ignore_index=True)
        return on_message

    def _make_on_error(self):
        def on_error(ws, error):
            if type(error) is KeyboardInterrupt:
                print("Keyboard Interrupt, closing websocket connection.")
            else:
                print("Error ", type(error), error)

        return on_error


    # Websocket Methods End
    ##########################################################################

    def exportCsv(self):
        assert(self.parent_path_.exists())

        export_path = self.parent_path_ / "data"/ f"{self.symbol_}_ticks" / f"{self.symbol_}.csv"
        self.trades_df_.to_csv(export_path)

        #TODO: export tick bars to a file
        export_path = self.parent_path_ / "data"/ f"{self.symbol_}_tickBars" / f"{self.symbol_}.csv"

    def listen(self):
        try:
            self.websocket.run_forever()

        except Exception as e:
            print("Exception in Producer. Flushing and Closing Producer.")
            print("Producer thread exception:", type(e).__name__, e)

        finally:
            print("Producer thread shutting down.")



    ##########################################################################
    # Tick/Dollar/Volume Bars


