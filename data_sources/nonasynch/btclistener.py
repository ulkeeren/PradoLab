import threading

from producer import AggTradeStreamerBase
from consumer import BarSampler


streamer = AggTradeStreamerBase("btcusdt")
consumer = BarSampler()

consuming_thread = threading.Thread(target=consumer.consume)
consuming_thread.start()

try:

    streamer.listen()
    consuming_thread.join()

except Exception as e:
    print(e)