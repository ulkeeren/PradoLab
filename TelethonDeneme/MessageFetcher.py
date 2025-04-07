from telethon import TelegramClient
from telethon import functions, types
import psycopg2
import asyncio

def connect(func):
    async def wrapper(self, *args, **kwargs):
        await self.client.start()
        await self.client.connect()
        return await func(self, *args, **kwargs)
    return wrapper

class MessageFetcher:
    def __init__(self):
        self.api_id = 25014959
        self.api_hash = "4b868b82401c39739dae1cde1f0a2066"
        self.client = TelegramClient('anon', self.api_id, self.api_hash)

        self.conn = psycopg2.connect(
            database="Deneme",
            user='postgres',
            password='postgres',
            host='localhost',
            port= '5432'
        )
        self.cur = self.conn.cursor()

    @connect
    async def createSingleChannelTable(self,username:str):
        self.cur.execute(f"""
            CREATE TABLE IF NOT EXISTS channel_messages.{username}
            (
                id bigint NOT NULL,
                author text COLLATE pg_catalog."default",
                datetime date,
                message text COLLATE pg_catalog."default",
                CONSTRAINT {username}_pkey PRIMARY KEY (id)
            )

            TABLESPACE pg_default;

            ALTER TABLE IF EXISTS channel_messages.{username}
                OWNER to postgres;"""
        )
        self.conn.commit()

    @connect
    async def createChannelTables(self):
        channelNames = await self.queryChannelNames()
        for id, in channelNames:
            await self.createSingleChannelTable(id)
    
    @connect
    async def queryChannelNames(self):
        self.cur.execute("SELECT username FROM peer_info.channels;")
        return self.cur.fetchall()

    @connect
    async def iterChannelMessages(self, channel_info:tuple):
        username = channel_info[0]
        
        async for message in self.client.iter_messages(entity=username):
            if message.text:
                #TODO: bu query'i doldur
                
                self.cur.execute(f"""
                INSERT INTO channel_messages.{username} (id, author, datetime, message)
                VALUES (%s, %s, %s, %s);
                """,
                (message.id, message.post_author, message.date, message.text))
                print(message.text)
            
        self.conn.commit()

    @connect
    async def iterChannels(self):
        channelNames = await self.queryChannelNames()
        for username in channelNames:
            print(username)
            await self.iterChannelMessages(username)


mf = MessageFetcher()
#Run this just once
asyncio.run(mf.iterChannels())
    

