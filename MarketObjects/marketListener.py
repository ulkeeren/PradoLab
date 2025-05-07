from websockets.asyncio.client import connect
from confluent_kafka import Producer
import asyncio

"""
from confluent_kafka import SerializingProducer
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroSerializer
from confluent_kafka.schema_registry import Schema
"""

def signal_handler():
    for task in asyncio.all_tasks():
        task.cancel()

#TODO: Adjust this function according to the guide in listening multiple streams
def define_endpoints(symbol):
    return f"wss://fstream.binance.com/ws/{symbol}@aggTrade"

#adjust producer configuration further when needed, this
def createProducer():
    conf = {
        'bootstrap.servers': 'localhost:9092'
    }

    return Producer(conf)


class MarketListener:
    def __init__(self,symbol):
        self.producer = createProducer()
        self.endpoints = define_endpoints(symbol)

    def end_stream(self):
        self.producer.flush()

    async def send_to_kafka(self,msg):
        self.producer.produce("binance_btcusdt_aggTrades",value=msg)

    async def listen(self):
        async with connect(self.endpoints) as market_stream:
            async for msg in market_stream:
                await self.send_to_kafka(msg)
                print(msg)



btc_listener = MarketListener("btcusdt")

try:
    asyncio.run(btc_listener.listen())

except KeyboardInterrupt:
    print("Keyboard Interrupted")
    btc_listener.end_stream()










