import threading
import time
import rel

rel.signal(2, rel.abort)

from producer import AggTradeStreamerBase
from consumer import BarSampler


streamer = AggTradeStreamerBase("btcusdt")
consumer = BarSampler()

producing_thread = threading.Thread(target=streamer.listen)
consuming_thread = threading.Thread(target=consumer.consume)

producing_thread.start()
#consuming_thread.start()

try:
    #consuming_thread.join()
    producing_thread.join()

except KeyboardInterrupt:
    print("Keyboard Interrupt. Shutting down.")

except Exception as e:
    print(e)