import asyncio
import pandas as pd
from pathlib import Path

class ProcessorBase:
    # These will consume websocket stream messages in themselves
    def __init__(self):
        self.parent_path_ = Path(__file__).resolve().parent
        self.queue = asyncio.Queue()
        self.running = False
        self.ticks_df = pd.DataFrame(columns=['e', 'E', 'a', 's', 'p', 'q', 'f', 'l', 'T', 'm'])

    async def start(self):
        self.running = True
        print("Processor Started")
        asyncio.create_task(self._worker())

    async def stop(self):
        self.running = False
        print("Processor Stopped")
        await self.queue.put(None)

    async def _worker(self):
        while self.running:
            data = await self.queue.get()
            if data is None:
                break

            await self.process(data)

    async def process(self,data):
        print("Processing...")

    async def submit(self,data):
        await self.queue.put(data)
