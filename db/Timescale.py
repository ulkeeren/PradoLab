import psycopg2 as ts
import multiprocessing as mp

class TimescaleConnection:
    def __init__(self,samplingQueues:list):
        self.conn = ts.connect(host="localhost",port=5432,user="postgres",password="postgres",database="CryptoData")
        self.cursor = self.conn.cursor()
        self.samplingQueues = samplingQueues
    
    def work(self):

        pass
    
        

tsCon = TimescaleConnection().cursor
