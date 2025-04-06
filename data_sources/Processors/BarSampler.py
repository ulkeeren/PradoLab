from data_sources.Processors.ProcessorBase import  ProcessorBase
import pandas as pd
class TickSampler(ProcessorBase):
    def __init__(self,ticks):
        super().__init__()
        self.bars = pd.DataFrame()
        self.ticks = ticks
        self.first_agg_trade_ = None

    async def process(self,data):
        self.ticks_df = pd.concat([self.ticks_df,pd.DataFrame([data])],ignore_index=True)

        if self.first_agg_trade_ is None:
            self.first_agg_trade_ = data["f"]

        if data["l"]-self.first_agg_trade_ >= 500:
            self.sample_bar()
            self.first_agg_trade_ = None
            del self.ticks_df

    def sample_bar(self):
        open = self.ticks_df.iloc[0]["p"]
        close = self.ticks_df.iloc[-1]["p"]
        high = self.ticks_df["p"].max()
        low = self.ticks_df["p"].min()
        volume = self.ticks_df["q"].sum()

        #TODO: add q*p (margin) too

        self.bars = pd.concat([self.bars, pd.DataFrame({
            "Open" : open,
            "High" : high,
            "Low" : low,
            "Close": close,
            "Volume" : volume,
            "Num_Tick" : self.ticks,
        })], ignore_index=True)

    def export_bars(self):
        self.bars.to_csv("bars.csv")

