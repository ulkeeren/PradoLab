from confluent_kafka import Consumer, KafkaError, KafkaException
import pandas as pd
import numpy as np
import asyncio



class FundamentalBarSampler:
    """"
    topic: Kafka topic to subsribe
    consumer_config: Kafka consumer config

    """
    def __init__(self, topic: list ,consumer_config: dict):
        self.consumer = Consumer(consumer_config)
        self.topic_ = topic
        self.consumer.subscribe(self.topic_)
        self.queue = asyncio.Queue()
        self.msg_counter = 0
        self.running = True

    def run(self):
        try:
            asyncio.run(self.sampleCycle())

        except KeyboardInterrupt:
            print("Keyboard Interrupted")
            self.stop()
            self.consumer.close()

    def stop(self):
        self.running = False

    async def sampleCycle(self):
        while self.running:
            await self.consume_trades()
            await self.work()

    #Override this
    async def work(self, threshold: int = 50):
        msg = await self.queue.get()
        self.msg_counter += 1
        print(msg.value())
        if self.msg_counter > threshold:
            print("Threshold triggered")
            self.msg_counter = 0


    async def consume_trades(self):
        msg = self.consumer.poll(timeout=1.0)
        if msg is None:
            pass

        else:
            await self.queue.put(msg)
            return


conf = {
    'bootstrap.servers': 'broker:29092',
    'group.id': 'marketConsumer',
    'enable.auto.commit': 'true',
    'auto.offset.reset': 'earliest'
}

processor = FundamentalBarSampler(topic=["binance_btcusdt_aggTrades"], consumer_config=conf)
processor.run()

