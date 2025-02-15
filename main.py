from telethon import TelegramClient
from telethon import functions, types
import psycopg2 

conn = psycopg2.connect(
   database="Deneme",
    user='postgres',
    password='postgres',
    host='5.tcp.eu.ngrok.io',
    port= '13764'
)

cur = conn.cursor()

cur.execute("Select * From channels")

api_id = 25014959  # Replace with your API ID
api_hash = "4b868b82401c39739dae1cde1f0a2066"  # Replace with your API hash

client = TelegramClient('anon', api_id, api_hash)


async def loopEndlesslyAllChannels(chatId:int):

    #These lists hold id's of chats, id's are of type int
    seen_chats = [chatId]
    visited_chats_queue = seen_chats.copy()

    while visited_chats_queue:

        current_chat_id = visited_chats_queue.pop(0)
        chatObjects = await client(functions.channels.GetChannelRecommendationsRequest(current_chat_id))

        chatsList = chatObjects.chats

        for chat in chatsList:
            if chat.id in seen_chats:
                #TODO:add neo4j relation
                continue

            else:
                seen_chats.append(chat.id)
                visited_chats_queue.append(chat.id)
                cur.execute("""
                INSERT INTO deneme_table.channels (id, title, parcount)
                VALUES (%s, %s, %s);
                """,
                (chat.id,chat.title, chat.participants_count))

                conn.commit()

                print(chat.id)

        if len(seen_chats) > 499:
            break


async def main():
    await client.start()
    await client.connect()
    await loopEndlesslyAllChannels(1459893400)



    # Getting information about yourself
    ## me = await client.get_me()

    # "me" is a user object. You can pretty-print
    # any Telegram object with the "stringify" method:
    ## print(me.stringify())

    # When you print something, you see a representation of it.
    # You can access all attributes of Telegram objects with
    # the dot operator. For example, to get the username:
    ## username = me.username
    ## print(username)
    ## print(me.phone)

    # You can print all the dialogs/conversations that you are part of:
    ## async for dialog in client.iter_dialogs():
    ##     print(dialog.name, 'has ID', dialog.id)

    # You can send messages to yourself...
    ## await client.send_message('me', 'Hello, myself!')
    # ...to some chat ID
    ## await client.send_message(-100123456, 'Hello, group!')
    # ...to your contacts
    ## await client.send_message('+34600123123', 'Hello, friend!')
    # ...or even to any username
    ## await client.send_message('username', 'Testing Telethon!')

    # You can, of course, use markdown in your messages:
    ##message = await client.send_message(
    ##    'me',
    ##    'This message has **bold**, `code`, __italics__ and '
    ##    'a [nice website](https://example.com)!',
    ##    link_preview=False
    ##)

    ##print(message.raw_text)

    ### You can reply to messages directly if you have a message object
    ##await message.reply('Cool!')

    # Or send files, songs, documents, albums...
    ## await client.send_file('me', '/home/me/Pictures/holidays.jpg')

    # You can print the message history of any chat:
    ## async for message in client.iter_messages('@mha_haber'):
    ##     print(message.id, message.text)

with client:
    client.loop.run_until_complete(main())