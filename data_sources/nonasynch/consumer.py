import json
import time

import pandas as pd
from kafka import KafkaConsumer, TopicPartition


class BarSampler:
    def __init__(self,threshold=500,partition_number = 0):

        self.bars = pd.DataFrame()
        self.ticks = pd.DataFrame()

        #Kafka Init

        self.consumer = KafkaConsumer(
            bootstrap_servers=['localhost:9092'],
            auto_offset_reset='earliest',
            enable_auto_commit=True,
            group_id='BarSamplers',
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
        )

        self.partition_number = partition_number
        self.partition = TopicPartition(topic="AggTrades", partition=self.partition_number)
        self.consumer.assign([self.partition])

        #Kafka Init End

        self.threshold = threshold

    def consume(self):
        first_trade = None
        one_bar_df = pd.DataFrame()

        while True:
            try:
                messages = self.receive_message()

                if messages is None:
                    break

                for msg in messages:
                    data = msg.value
                    one_bar_df = pd.concat([one_bar_df,pd.DataFrame([data])],ignore_index=True)

                    if first_trade is None :
                        first_trade = data["f"]

                    if data["l"] - first_trade >= self.threshold :
                        first_trade = None
                        self.sample_bar(one_bar_df)

            except KeyboardInterrupt:
                print("Keyboard Interrupt, Exiting Consumer")
                self.consumer.close()

    def receive_message(self):
        try:
            records = self.consumer.poll(timeout_ms=1000)
            return records[self.partition]

        except Exception as e:
            if type(e) is KeyError:
                print("Key Error in consumer.")
                self.close()
                return None


    def sample_bar(self,ticks_df):
        open = ticks_df.iloc[0]["p"]
        close = ticks_df.iloc[-1]["p"]
        high = ticks_df["p"].max()
        low = ticks_df["p"].min()

        last_trade = ticks_df.iloc[-1]


        self.bars = pd.concat([self.bars, pd.DataFrame([{
            "Open": open,
            "High": high,
            "Low": low,
            "Close": close,
            "Num_Tick": last_trade["l"] - ticks_df.iloc[0]["f"],
        }])], ignore_index=True)

        print("Sampled a bar")

    def export_bars(self):
        self.bars.to_csv("bars.csv")

    def close(self):
        self.consumer.close()


