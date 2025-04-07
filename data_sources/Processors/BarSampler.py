
from data_sources.Processors.ProcessorBase import  ProcessorBase
import pandas as pd
class TickSampler(ProcessorBase):
    def __init__(self,ticks):
        super().__init__()
        self.bars = pd.DataFrame()
        self.ticks = ticks
        self.first_agg_trade_ = None


    async def process(self,data):
        print("Tick Process...")
        self.ticks_df = pd.concat([self.ticks_df,pd.DataFrame([data])],ignore_index=True)

        if self.first_agg_trade_ is None:
            self.first_agg_trade_ = data["f"]

        if data["l"]-self.first_agg_trade_ >= 500:
            await self.sample_bar()
            self.first_agg_trade_ = None
            self.ticks_df = self.ticks_df[0:0]

    async def sample_bar(self):

        open = self.ticks_df.iloc[0]["p"]
        close = self.ticks_df.iloc[-1]["p"]
        high = self.ticks_df["p"].max()
        low = self.ticks_df["p"].min()
        #volume = self.ticks_df["q"].sum()

        last_trade = self.ticks_df.iloc[-1]

        #TODO: add q*p (margin) and volume too

        self.bars = pd.concat([self.bars, pd.DataFrame([{
            "Open" : open,
            "High" : high,
            "Low" : low,
            "Close": close,
            "Num_Tick" : last_trade["l"] - self.first_agg_trade_,
        }])], ignore_index=True)

        print("Sampled a bar")

    #TODO: düzgün çalışmasını sağla
    async def export_bars(self,path):
        self.bars.to_csv(path)
        print(f"Bar csv file exported to Path: {path}")

